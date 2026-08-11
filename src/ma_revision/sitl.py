"""Software-only 6-DoF multirotor software-in-the-loop harness (roadmap RM08/RM09).

The manuscript's certificate is written in acceleration-command coordinates: the
supervisory controller emits a commanded acceleration and the plant is a double
integrator that realises it up to a declared process-acceleration bound. The
roadmap's strongest objection is that this abstraction is doing unearned work --
a real multirotor cannot realise an arbitrary acceleration instantly, because
lateral acceleration requires tilting the airframe first, and tilting takes time.

This module answers that objection in software. It replaces the double
integrator with a rigid-body quadrotor driven by a cascaded position/attitude
tracking controller, keeps the frozen supervisory controller *exactly* as it is,
and measures the acceleration the airframe actually achieves against the one the
certificate assumed.

What this is
------------
A standard rigid-body quadrotor model (Newton-Euler, geometric attitude control
on SO(3)) with representative small-quadrotor parameters, integrated at a
sub-millisecond inner step beneath the 20 ms supervisory sample. Pure NumPy: no
PX4, no Gazebo, no ROS, no external platform dependency, and `src/ma_isrl` is
untouched.

What this is **not**
--------------------
It is not hardware validation, and it is not a validated model of any specific
airframe. It substitutes one simulation for another, more demanding one. Every
claim derived from it is stated as a statement about this harness.

Injection points (RM09)
-----------------------
Because the harness owns its own control loop -- unlike the frozen simulator,
which does not expose one -- observation delay, command lag and
plant/certificate mismatch are natural parameters here rather than edits to a
frozen file. Each is swept separately so its effect is attributable.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import numpy as np

Array = np.ndarray

GRAVITY = 9.80665
E3 = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultirotorParams:
    """Representative small quadrotor.

    Values are ordinary for a ~0.9 kg research quadrotor. They are *declared*
    rather than fitted: no airframe identification is claimed.
    """

    mass: float = 0.90
    inertia: tuple[float, float, float] = (0.0049, 0.0049, 0.0088)
    arm_length: float = 0.17
    thrust_to_weight: float = 2.6
    #: Geometric attitude controller gains (per unit inertia).
    attitude_gain: float = 210.0
    rate_gain: float = 26.0
    #: Body-frame torque limit, N m.
    torque_limit: float = 0.45
    #: Inner integration substeps per supervisory sample.
    substeps: int = 40

    @property
    def max_thrust(self) -> float:
        return self.thrust_to_weight * self.mass * GRAVITY

    @property
    def inertia_matrix(self) -> Array:
        return np.diag(np.asarray(self.inertia, dtype=float))


@dataclass(frozen=True)
class Perturbation:
    """The three roadmap injection points, plus a no-op default.

    ``mass_scale``/``thrust_scale``/``drag_bias`` are *plant* properties; the
    tracking controller keeps using the nominal values, so a scale other than
    1.0 is a genuine plant/certificate mismatch rather than a re-tuning.
    """

    #: Samples of delay between the true state and the state the supervisor sees.
    observation_delay_samples: int = 0
    #: First-order lag applied to the supervisory command, seconds.
    command_lag_seconds: float = 0.0
    #: Plant mass divided by the mass the controller assumes.
    mass_scale: float = 1.0
    #: Realised thrust divided by commanded thrust.
    thrust_scale: float = 1.0
    #: Additive linear drag present in the plant but unknown to the controller.
    drag_bias: float = 0.0

    @property
    def is_nominal(self) -> bool:
        return (
            self.observation_delay_samples == 0
            and self.command_lag_seconds == 0.0
            and self.mass_scale == 1.0
            and self.thrust_scale == 1.0
            and self.drag_bias == 0.0
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "observation_delay_samples": int(self.observation_delay_samples),
            "command_lag_seconds": float(self.command_lag_seconds),
            "mass_scale": float(self.mass_scale),
            "thrust_scale": float(self.thrust_scale),
            "drag_bias": float(self.drag_bias),
        }


# ---------------------------------------------------------------------------
# Rigid-body kinematics
# ---------------------------------------------------------------------------


def hat(vector: Array) -> Array:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def vee(matrix: Array) -> Array:
    return np.array([matrix[2, 1], matrix[0, 2], matrix[1, 0]])


def orthonormalise(rotation: Array) -> Array:
    """Project back onto SO(3); integration drift would otherwise accumulate."""

    u, _, vt = np.linalg.svd(rotation)
    corrected = u @ vt
    if np.linalg.det(corrected) < 0.0:
        u[:, -1] *= -1.0
        corrected = u @ vt
    return corrected


def desired_attitude(reference_acceleration: Array, params: MultirotorParams,
                     yaw: float = 0.0) -> tuple[Array, Array]:
    """Thrust vector and desired rotation for a commanded acceleration.

    The commanded acceleration fixes the direction of body ``z`` completely;
    yaw remains free and is held at ``yaw``. This is the step that makes lateral
    acceleration attitude-limited: ``b3`` must rotate before the thrust vector
    can point where the supervisor asked.
    """

    force = params.mass * (np.asarray(reference_acceleration, dtype=float) + GRAVITY * E3)
    magnitude = float(np.linalg.norm(force))
    if magnitude < 1e-9:
        b3 = E3.copy()
    else:
        b3 = force / magnitude
    heading = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    b2 = np.cross(b3, heading)
    norm = float(np.linalg.norm(b2))
    if norm < 1e-6:  # degenerate: thrust axis parallel to the heading
        heading = np.array([0.0, 1.0, 0.0])
        b2 = np.cross(b3, heading)
        norm = float(np.linalg.norm(b2))
    b2 = b2 / norm
    b1 = np.cross(b2, b3)
    return force, np.column_stack([b1, b2, b3])


def attitude_torque(rotation: Array, angular_velocity: Array, desired: Array,
                    params: MultirotorParams) -> Array:
    """Geometric attitude control on SO(3), with a saturated torque."""

    error_rotation = 0.5 * vee(desired.T @ rotation - rotation.T @ desired)
    inertia = params.inertia_matrix
    torque = (
        -params.attitude_gain * inertia @ error_rotation
        - params.rate_gain * inertia @ angular_velocity
        + np.cross(angular_velocity, inertia @ angular_velocity)
    )
    return np.clip(torque, -params.torque_limit, params.torque_limit)


# ---------------------------------------------------------------------------
# Vehicle state
# ---------------------------------------------------------------------------


@dataclass
class VehicleState:
    position: Array
    velocity: Array
    rotation: Array
    angular_velocity: Array

    @classmethod
    def hovering(cls, position: Array, velocity: Array) -> "VehicleState":
        return cls(
            position=np.asarray(position, dtype=float).copy(),
            velocity=np.asarray(velocity, dtype=float).copy(),
            rotation=np.eye(3),
            angular_velocity=np.zeros(3),
        )

    def tilt_angle(self) -> float:
        """Angle between body z and world z, radians."""

        return float(np.arccos(np.clip(self.rotation[2, 2], -1.0, 1.0)))


def step_vehicle(
    state: VehicleState,
    reference_acceleration: Array,
    dt: float,
    params: MultirotorParams,
    perturbation: Perturbation = Perturbation(),
) -> tuple[VehicleState, Array, dict[str, float]]:
    """Advance one supervisory sample and report the acceleration achieved.

    The controller uses ``params`` as declared; the plant uses the perturbed
    mass, thrust scale and drag. Returns the new state, the mean achieved
    acceleration over the sample, and per-sample diagnostics.
    """

    inner_dt = dt / params.substeps
    plant_mass = params.mass * perturbation.mass_scale
    inertia = params.inertia_matrix
    inertia_inverse = np.linalg.inv(inertia)

    position = state.position.copy()
    velocity = state.velocity.copy()
    rotation = state.rotation.copy()
    omega = state.angular_velocity.copy()

    start_velocity = velocity.copy()
    saturated = 0
    peak_tilt = 0.0

    for _ in range(params.substeps):
        force, desired = desired_attitude(reference_acceleration, params)
        # thrust is the projection of the demanded force onto the current body z
        thrust = float(force @ (rotation @ E3))
        thrust = float(np.clip(thrust, 0.0, params.max_thrust))
        if thrust >= params.max_thrust - 1e-9:
            saturated += 1
        torque = attitude_torque(rotation, omega, desired, params)

        realised_thrust = thrust * perturbation.thrust_scale
        acceleration = (
            realised_thrust / plant_mass * (rotation @ E3)
            - GRAVITY * E3
            - perturbation.drag_bias * velocity
        )
        position = position + inner_dt * velocity + 0.5 * inner_dt**2 * acceleration
        velocity = velocity + inner_dt * acceleration
        omega = omega + inner_dt * (inertia_inverse @ (torque - np.cross(omega, inertia @ omega)))
        rotation = orthonormalise(rotation + inner_dt * (rotation @ hat(omega)))
        peak_tilt = max(peak_tilt, float(np.arccos(np.clip(rotation[2, 2], -1.0, 1.0))))

    achieved = (velocity - start_velocity) / dt
    diagnostics = {
        "thrust_saturated_fraction": saturated / params.substeps,
        "peak_tilt_rad": peak_tilt,
    }
    return (
        VehicleState(position, velocity, rotation, omega),
        achieved,
        diagnostics,
    )


# ---------------------------------------------------------------------------
# Reference acceleration
# ---------------------------------------------------------------------------


def reference_acceleration(command: Array, velocity: Array, uav_params: Any) -> Array:
    """The acceleration the frozen double-integrator plant would have produced.

    ``uav_dynamics`` in the frozen simulator is
    ``v_dot = control_effectiveness * u - actual_drag * v + wind``. Tracking
    *that* signal is what makes the SITL comparison meaningful: any difference
    is attributable to the airframe, not to a different control law.
    """

    return (
        np.asarray(uav_params.control_effectiveness, dtype=float) * np.asarray(command, dtype=float)
        - np.asarray(uav_params.actual_drag, dtype=float) * np.asarray(velocity, dtype=float)
        + np.asarray(uav_params.wind_acceleration, dtype=float)
    )


# ---------------------------------------------------------------------------
# Reporting vocabulary
# ---------------------------------------------------------------------------

#: Outcomes a SITL run can end in. Separated so that an airframe limitation is
#: never reported as a certificate failure, or the reverse.
SITL_OUTCOMES = (
    "completed",
    "tube_exit",
    "separation_violated",
    "obstacle_violated",
    "thrust_saturated",
    "attitude_diverged",
    "plan_unavailable",
)

#: Above this tilt the small-angle behaviour of the cascade is no longer
#: credible and the run is reported as diverged rather than as a safety result.
DIVERGENCE_TILT_RAD = 1.2


def classify(record: dict[str, Any]) -> str:
    if not record.get("plan_valid", True):
        return "plan_unavailable"
    if record.get("tube_exit_step") is not None:
        return "tube_exit"
    if record.get("max_tilt_rad", 0.0) >= DIVERGENCE_TILT_RAD:
        return "attitude_diverged"
    if record.get("minimum_pairwise_separation_margin", 1.0) < 0.0:
        return "separation_violated"
    if record.get("minimum_obstacle_margin", 1.0) < 0.0:
        return "obstacle_violated"
    return "completed"


# ---------------------------------------------------------------------------
# Airframe calibration
# ---------------------------------------------------------------------------

#: Constant-jerk ramps used to identify the airframe's acceleration-tracking
#: lag. Fixed here so the calibration is not tuned per campaign.
CALIBRATION_JERKS = (0.5, 1.0, 2.0, 4.0)


def identify_attitude_time_constant(
    params: MultirotorParams,
    sample_period: float = 0.02,
    samples: int = 80,
) -> dict[str, float]:
    """Identify the acceleration-tracking lag from constant-jerk ramps.

    Under a constant commanded jerk ``j`` the cascade settles to a steady
    acceleration deficit ``e = tau * j``. Fitting ``e`` against ``j`` through the
    origin therefore identifies ``tau`` directly, which is what makes the
    compatibility condition ``j <= epsilon_a / tau`` meaningful.

    Only low jerks are used: at high jerk the attitude loop saturates and the
    relation stops being linear, so including those points would bias ``tau``
    downwards and overstate how trackable the certificate is.
    """

    jerks, deficits = [], []
    for jerk in CALIBRATION_JERKS:
        state = VehicleState.hovering(np.zeros(3), np.zeros(3))
        errors = []
        for step in range(samples):
            command = np.array([jerk * sample_period * (step + 1), 0.0, 0.0])
            state, achieved, _ = step_vehicle(state, command, sample_period, params)
            errors.append(float(np.linalg.norm(achieved - command)))
        jerks.append(jerk)
        deficits.append(float(np.mean(errors[-10:])))

    jerk_array = np.asarray(jerks)
    deficit_array = np.asarray(deficits)
    # least squares through the origin
    tau = float(jerk_array @ deficit_array / (jerk_array @ jerk_array))
    predicted = tau * jerk_array
    residual = float(np.max(np.abs(predicted - deficit_array)))
    return {
        "attitude_time_constant_s": tau,
        "calibration_jerks_mps3": list(jerk_array),
        "steady_deficits_mps2": list(deficit_array),
        "max_fit_residual_mps2": residual,
        "method": (
            "least squares through the origin of steady acceleration deficit "
            "against constant commanded jerk, low-jerk ramps only"
        ),
    }
