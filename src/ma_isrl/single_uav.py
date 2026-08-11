"""Single-UAV Integral Safe Reinforcement Learning feasibility model.

The module reimplements the command-level ideas from the supplied race-car
prototype for a three-dimensional acceleration-controlled point-mass UAV. The
command is net Cartesian acceleration after an assumed inner-loop gravity and
attitude compensation. It
is intentionally independent of a flight simulator: the purpose of this stage
is to validate the learning and safety mechanisms before adding multi-agent or
rotor-level complexity.

The critic always learns from the acceleration that was applied after command
bounds, rate limits, and the HOCBF safety projection.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter
from typing import Optional, Sequence

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import Bounds, LinearConstraint, minimize


Array = np.ndarray


def _array(values: Sequence[float]) -> Array:
    return np.asarray(values, dtype=float)


@dataclass
class UAVParams:
    """High-level point-mass UAV parameters used by the SIL model.

    The action is net Cartesian acceleration; gravity compensation and the
    attitude/thrust inner loop are outside this first feasibility model.
    """

    nominal_drag: Array = field(
        default_factory=lambda: _array([0.18, 0.18, 0.22])
    )
    actual_drag: Array = field(
        default_factory=lambda: _array([0.22, 0.16, 0.27])
    )
    control_effectiveness: Array = field(
        default_factory=lambda: _array([0.92, 1.05, 0.90])
    )
    wind_acceleration: Array = field(
        default_factory=lambda: _array([0.16, -0.12, 0.08])
    )
    acceleration_limit: Array = field(
        default_factory=lambda: _array([3.0, 3.0, 3.0])
    )
    acceleration_rate_limit: Array = field(
        default_factory=lambda: _array([10.0, 10.0, 10.0])
    )
    speed_limit: float = 5.0

    def __post_init__(self) -> None:
        for name in (
            "nominal_drag",
            "actual_drag",
            "control_effectiveness",
            "wind_acceleration",
            "acceleration_limit",
            "acceleration_rate_limit",
        ):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (3,) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be a finite length-three vector")
            setattr(self, name, value.copy())
        if np.any(self.nominal_drag < 0.0) or np.any(self.actual_drag < 0.0):
            raise ValueError("drag coefficients must be non-negative")
        if np.any(self.control_effectiveness <= 0.0):
            raise ValueError("control effectiveness must be positive")
        if np.any(self.acceleration_limit <= 0.0):
            raise ValueError("acceleration limits must be positive")
        if np.any(self.acceleration_rate_limit <= 0.0):
            raise ValueError("acceleration-rate limits must be positive")
        if self.speed_limit <= 0.0:
            raise ValueError("speed_limit must be positive")


@dataclass(frozen=True)
class Obstacle:
    """Stationary spherical obstacle."""

    center: Array
    radius: float
    margin: float = 0.15

    def __post_init__(self) -> None:
        center = np.asarray(self.center, dtype=float)
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            raise ValueError("obstacle center must be a finite length-three vector")
        if self.radius <= 0.0 or self.margin < 0.0:
            raise ValueError("obstacle radius must be positive and margin non-negative")
        object.__setattr__(self, "center", center.copy())

    @property
    def effective_radius(self) -> float:
        return float(self.radius + self.margin)


@dataclass
class Scenario:
    """Fixed-goal single-UAV scenario."""

    name: str
    initial_position: Array
    initial_velocity: Array
    goal_position: Array
    obstacles: tuple[Obstacle, ...] = ()
    waypoints: tuple[Array, ...] = ()
    waypoint_tolerance: float = 0.18

    def __post_init__(self) -> None:
        for name in ("initial_position", "initial_velocity", "goal_position"):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (3,) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be a finite length-three vector")
            setattr(self, name, value.copy())
        self.obstacles = tuple(self.obstacles)
        converted_waypoints: list[Array] = []
        for waypoint in self.waypoints:
            value = np.asarray(waypoint, dtype=float)
            if value.shape != (3,) or not np.all(np.isfinite(value)):
                raise ValueError("every waypoint must be a finite length-three vector")
            converted_waypoints.append(value.copy())
        self.waypoints = tuple(converted_waypoints)
        if self.waypoint_tolerance <= 0.0:
            raise ValueError("waypoint_tolerance must be positive")


def default_tracking_scenario() -> Scenario:
    """Development hover task used to check learning under uncertainty."""

    return Scenario(
        name="uncertain_hover",
        initial_position=_array([-1.8, -1.1, 0.8]),
        initial_velocity=_array([0.15, -0.05, 0.0]),
        goal_position=_array([0.0, 0.0, 2.0]),
    )


def obstacle_stress_scenario() -> Scenario:
    """Matched stress case in which the direct route crosses an obstacle."""

    return Scenario(
        name="obstacle_crossing",
        initial_position=_array([-2.2, 0.0, 1.5]),
        initial_velocity=np.zeros(3),
        goal_position=_array([2.2, 0.0, 1.5]),
        obstacles=(
            Obstacle(center=_array([0.0, 0.0, 1.5]), radius=0.65, margin=0.15),
        ),
    )


def obstacle_navigation_scenario() -> Scenario:
    """Reach the goal using a prespecified waypoint around the obstacle."""

    return Scenario(
        name="obstacle_waypoint_navigation",
        initial_position=_array([-2.2, 0.0, 1.5]),
        initial_velocity=np.zeros(3),
        goal_position=_array([2.2, 0.0, 1.5]),
        obstacles=(
            Obstacle(center=_array([0.0, 0.0, 1.5]), radius=0.65, margin=0.15),
        ),
        waypoints=(_array([0.0, 0.80, 1.5]),),
        waypoint_tolerance=0.20,
    )


def randomized_tracking_case(seed: int) -> tuple[UAVParams, Scenario]:
    """Sample a reproducible WP1 development case.

    This distribution is deliberately broader than the original fixed hover
    case, but remains within the high-level point-mass model's intended range.
    It is a development distribution and is not the protected WP1 gate.
    """

    rng = np.random.default_rng(seed)
    nominal = UAVParams()
    params = UAVParams(
        nominal_drag=nominal.nominal_drag,
        actual_drag=nominal.nominal_drag * rng.uniform(0.65, 1.45, size=3),
        control_effectiveness=rng.uniform(0.75, 1.25, size=3),
        wind_acceleration=rng.uniform(-0.35, 0.35, size=3),
        acceleration_limit=nominal.acceleration_limit,
        acceleration_rate_limit=nominal.acceleration_rate_limit,
        speed_limit=nominal.speed_limit,
    )
    goal = np.array(
        [rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(1.4, 2.6)]
    )
    offset = np.array(
        [rng.uniform(-2.5, -1.0), rng.uniform(-1.6, 1.6), rng.uniform(-1.2, 0.4)]
    )
    scenario = Scenario(
        name=f"randomized_hover_{seed}",
        initial_position=goal + offset,
        initial_velocity=rng.uniform(-0.35, 0.35, size=3),
        goal_position=goal,
    )
    return params, scenario


def randomized_obstacle_navigation_case(seed: int) -> tuple[UAVParams, Scenario]:
    """Sample a safety-active waypoint-navigation development case."""

    params, _ = randomized_tracking_case(seed)
    # The waypoint benchmark requires enough command slew authority for the
    # rate-limited input box to remain compatible with the hard HOCBF.  A
    # 12 m/s^3 acceleration slew limit passed the 50-case development
    # feasibility sweep without fallback; the hover benchmark retains the
    # original 10 m/s^3 assumption.
    params.acceleration_rate_limit[:] = 12.0
    rng = np.random.default_rng(seed + 104_729)
    altitude = float(rng.uniform(1.3, 2.5))
    obstacle_radius = float(rng.uniform(0.60, 0.70))
    margin = 0.15
    effective_radius = obstacle_radius + margin
    side = 1.0 if rng.random() >= 0.5 else -1.0
    waypoint_clearance = float(rng.uniform(0.87, 0.94) * effective_radius)
    start_x = float(rng.uniform(-2.5, -2.0))
    goal_x = float(rng.uniform(2.0, 2.5))
    center_y = float(rng.uniform(-0.08, 0.08))
    initial_position = np.array(
        [start_x, center_y + rng.uniform(-0.06, 0.06), altitude]
    )
    goal_position = np.array(
        [goal_x, center_y + rng.uniform(-0.06, 0.06), altitude]
    )
    obstacle_center = np.array([0.0, center_y, altitude])
    waypoint = np.array(
        [0.0, center_y + side * waypoint_clearance, altitude]
    )
    scenario = Scenario(
        name=f"randomized_obstacle_navigation_{seed}",
        initial_position=initial_position,
        initial_velocity=rng.uniform(-0.12, 0.12, size=3),
        goal_position=goal_position,
        obstacles=(Obstacle(obstacle_center, obstacle_radius, margin),),
        waypoints=(waypoint,),
        waypoint_tolerance=0.20,
    )
    return params, scenario


@dataclass
class LearningParams:
    """Integral RL, command projection, and HOCBF settings."""

    dt: float = 0.02
    window: float = 0.30
    discount_rate: float = 0.12
    critic_step_size: float = 0.035
    learn_every: int = 2

    exploration_time: float = 7.0
    exploration_tau: float = 0.28
    exploration_std: Array = field(
        default_factory=lambda: _array([0.22, 0.22, 0.18])
    )
    learned_actor_start_time: float = 5.0
    learned_actor_blend_time: float = 4.0

    # z = [position error (3), velocity error (3), integrated position
    #      error (3), previous applied action (3)]
    state_scale: Array = field(
        default_factory=lambda: _array(
            [2.5, 2.5, 1.8, 1.5, 1.5, 1.2, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]
        )
    )
    action_scale: Array = field(default_factory=lambda: _array([3.0, 3.0, 3.0]))
    state_cost: Array = field(
        default_factory=lambda: np.diag(
            [
                10.0,
                10.0,
                12.0,
                3.0,
                3.0,
                4.0,
                1.6,
                1.6,
                2.0,
                0.03,
                0.03,
                0.03,
            ]
        )
    )
    action_cost: Array = field(
        default_factory=lambda: np.diag([0.18, 0.18, 0.22])
    )

    min_action_hessian_eigenvalue: float = 0.03
    max_action_hessian_eigenvalue: float = 40.0
    max_action_hessian_condition: float = 300.0
    max_critic_step_norm: float = 0.012
    max_abs_hessian_entry: float = 800.0
    max_actor_bias: float = 0.8
    max_actor_change: float = 1.0

    excitation_window: int = 320
    excitation_min_samples: int = 60
    excitation_min_rank: int = 18
    excitation_rank_tolerance: float = 1e-7
    excitation_check_every: int = 10
    min_feature_increment_norm: float = 1e-10

    hocbf_alpha_1: float = 2.0
    hocbf_alpha_2: float = 2.0
    hocbf_robust_margin: float = 0.0
    qp_deadline_ms: float = 20.0
    qp_feasibility_tolerance: float = 2e-6
    integral_error_limit: Array = field(
        default_factory=lambda: _array([4.0, 4.0, 4.0])
    )

    def __post_init__(self) -> None:
        self.exploration_std = np.asarray(self.exploration_std, dtype=float).copy()
        self.state_scale = np.asarray(self.state_scale, dtype=float).copy()
        self.action_scale = np.asarray(self.action_scale, dtype=float).copy()
        self.state_cost = np.asarray(self.state_cost, dtype=float).copy()
        self.action_cost = np.asarray(self.action_cost, dtype=float).copy()
        self.integral_error_limit = np.asarray(
            self.integral_error_limit, dtype=float
        ).copy()
        if self.exploration_std.shape != (3,):
            raise ValueError("exploration_std must have shape (3,)")
        if self.state_scale.shape != (12,) or np.any(self.state_scale <= 0.0):
            raise ValueError("state_scale must be positive with shape (12,)")
        if self.action_scale.shape != (3,) or np.any(self.action_scale <= 0.0):
            raise ValueError("action_scale must be positive with shape (3,)")
        if self.state_cost.shape != (12, 12):
            raise ValueError("state_cost must have shape (12, 12)")
        if self.action_cost.shape != (3, 3):
            raise ValueError("action_cost must have shape (3, 3)")
        if (
            self.integral_error_limit.shape != (3,)
            or np.any(self.integral_error_limit <= 0.0)
        ):
            raise ValueError("integral_error_limit must be positive with shape (3,)")
        if self.dt <= 0.0 or self.window < self.dt:
            raise ValueError("dt must be positive and window must be at least dt")


@dataclass
class CriticDiagnostics:
    bellman_error: float = np.nan
    updated: bool = False
    rollback: bool = False
    excitation_rank: int = 0
    excitation_min_singular: float = 0.0
    action_hessian_min_eigenvalue: float = np.nan
    action_hessian_condition: float = np.nan
    update_step_norm: float = 0.0
    reason: str = ""


@dataclass
class SafetyDiagnostics:
    status: str = "not_run"
    solve_time_ms: float = 0.0
    intervention_norm_normalized: float = 0.0
    min_h: float = np.nan
    min_constraint_residual: float = np.nan
    fallback_used: bool = False
    deadline_missed: bool = False
    reason: str = ""


@dataclass
class SimulationResult:
    states: Array
    references: Array
    integral_errors: Array
    waypoint_indices: Array
    learner_states: Array
    actions_raw: Array
    actions_nominal: Array
    actions_applied: Array
    costs: Array
    physical_costs: Array
    bellman_errors: Array
    critic_updated: Array
    critic_rollback: Array
    critic_reasons: Array
    excitation_rank: Array
    excitation_min_singular: Array
    action_hessian_min_eigenvalue: Array
    action_hessian_condition: Array
    safety_intervention: Array
    safety_solve_ms: Array
    safety_fallback: Array
    safety_deadline_miss: Array
    safety_constraint_residual: Array
    barrier_values: Array
    action_projected: Array
    final_critic_hessian: Array
    learned_hover_action: Array
    params: UAVParams
    learning: LearningParams
    scenario: Scenario
    training: bool
    exploration: bool
    safety_enabled: bool


@dataclass
class BellmanReplayDataset:
    feature_increments: Array
    targets: Array
    episode_ids: Array

    @property
    def sample_count(self) -> int:
        return int(self.targets.size)


@dataclass
class ReplayDiagnostics:
    sample_count: int
    feature_count: int
    rank: int
    condition_number: float
    prior_train_rms: float
    prior_validation_rms: float
    fitted_train_rms: float
    fitted_validation_rms: float
    actor_valid: bool
    ridge: float


@dataclass
class ReplayFitResult:
    hessian: Array
    diagnostics: ReplayDiagnostics


@dataclass
class OneStepReplayDataset:
    states: Array
    actions: Array
    next_states: Array
    learning_stage_costs: Array
    physical_stage_costs: Array
    episode_ids: Array

    @property
    def sample_count(self) -> int:
        return int(self.actions.shape[0])


@dataclass
class FittedQDiagnostics:
    sample_count: int
    feature_count: int
    rank: int
    condition_number: float
    iterations: int
    ridge: float
    cost_kind: str
    accepted_blend: float
    train_td_rms: float
    validation_td_rms: float
    actor_valid: bool


@dataclass
class FittedQResult:
    hessian: Array
    diagnostics: FittedQDiagnostics


@dataclass
class PolicyValidationResult:
    hessian: Array
    chosen_blend: float
    mean_delta_percent: float
    worst_delta_percent: float
    case_deltas_percent: Array
    accepted: bool


def reference_state(scenario: Scenario, target_position: Optional[Array] = None) -> Array:
    """Return a hover reference [position, velocity]."""

    target = scenario.goal_position if target_position is None else target_position
    return np.concatenate([np.asarray(target, dtype=float), np.zeros(3)])


def learner_state(
    state: Array,
    target_position: Array,
    integral_error: Array,
    previous_action: Array,
) -> Array:
    state = np.asarray(state, dtype=float)
    if state.shape != (6,):
        raise ValueError("state must have shape (6,)")
    tracking = state - np.concatenate(
        [np.asarray(target_position, dtype=float), np.zeros(3)]
    )
    return np.concatenate(
        [
            tracking,
            np.asarray(integral_error, dtype=float),
            np.asarray(previous_action, dtype=float),
        ]
    )


def uav_dynamics(state: Array, action: Array, params: UAVParams) -> Array:
    """Continuous high-level UAV dynamics."""

    state = np.asarray(state, dtype=float)
    action = np.asarray(action, dtype=float)
    position_dot = state[3:]
    velocity_dot = (
        params.control_effectiveness * action
        - params.actual_drag * state[3:]
        + params.wind_acceleration
    )
    return np.concatenate([position_dot, velocity_dot])


def rk4_step(state: Array, action: Array, dt: float, params: UAVParams) -> Array:
    k1 = uav_dynamics(state, action, params)
    k2 = uav_dynamics(state + 0.5 * dt * k1, action, params)
    k3 = uav_dynamics(state + 0.5 * dt * k2, action, params)
    k4 = uav_dynamics(state + dt * k3, action, params)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def augmented_nominal_dynamics(
    params: UAVParams, learning: LearningParams
) -> tuple[Array, Array]:
    """Return nominal discrete dynamics for the 12-state LQI/critic model."""

    dt = learning.dt
    identity = np.eye(3)
    drag_step = np.diag(np.maximum(0.0, 1.0 - params.nominal_drag * dt))

    physical_a = np.block(
        [[identity, dt * identity], [np.zeros((3, 3)), drag_step]]
    )
    physical_b = np.vstack([0.5 * dt * dt * identity, dt * identity])

    # State: position error, velocity error, integrated position error, and
    # previous applied acceleration. The integral state supplies offset-free
    # rejection of constant wind/model mismatch; the previous action makes the
    # rate limiter observable to the learner.
    a = np.zeros((12, 12), dtype=float)
    b = np.zeros((12, 3), dtype=float)
    a[:6, :6] = physical_a
    b[:6, :] = physical_b
    a[6:9, :3] = dt * identity
    a[6:9, 6:9] = identity
    b[9:, :] = identity
    return a, b


def local_lqi_design(params: UAVParams, learning: LearningParams) -> tuple[Array, Array]:
    """Discount-consistent discrete LQI initializer.

    The critic uses an exponentially discounted Bellman equation. The LQI
    initializer therefore solves the matching discounted Riccati equation
    instead of the ordinary undiscounted DARE.
    """

    a, b = augmented_nominal_dynamics(params, learning)
    q = learning.state_cost * learning.dt
    r = learning.action_cost * learning.dt
    gamma = float(np.exp(-learning.discount_rate * learning.dt))
    sqrt_gamma = float(np.sqrt(gamma))
    p = solve_discrete_are(sqrt_gamma * a, sqrt_gamma * b, q, r)
    gain = np.linalg.solve(
        r + gamma * b.T @ p @ b,
        gamma * b.T @ p @ a,
    )
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(a - b @ gain))))
    if not np.all(np.isfinite(p)) or spectral_radius >= 1.0:
        raise RuntimeError("single-UAV LQI initialization is not stabilizing")
    return gain, p


def action_bounds(params: UAVParams) -> tuple[Array, Array]:
    return -params.acceleration_limit.copy(), params.acceleration_limit.copy()


def project_action(
    action: Array,
    previous_action: Array,
    params: UAVParams,
    learning: LearningParams,
) -> tuple[Array, bool]:
    lower, upper = action_bounds(params)
    max_delta = params.acceleration_rate_limit * learning.dt
    lower = np.maximum(lower, np.asarray(previous_action, dtype=float) - max_delta)
    upper = np.minimum(upper, np.asarray(previous_action, dtype=float) + max_delta)
    projected = np.clip(np.asarray(action, dtype=float), lower, upper)
    changed = not np.allclose(projected, action, atol=1e-12, rtol=0.0)
    return projected, changed


class BandLimitedExplorer:
    def __init__(
        self, learning: LearningParams, rng: np.random.Generator
    ) -> None:
        self.learning = learning
        self.rng = rng
        self.state = np.zeros(3, dtype=float)
        self.decay = float(
            np.exp(-learning.dt / max(learning.exploration_tau, learning.dt))
        )
        self.noise_gain = float(np.sqrt(max(0.0, 1.0 - self.decay**2)))

    def sample(self) -> Array:
        white = self.rng.normal(size=3)
        self.state = (
            self.decay * self.state
            + self.noise_gain * self.learning.exploration_std * white
        )
        return self.state.copy()


def _upper_indices(size: int) -> tuple[Array, Array]:
    return np.triu_indices(size)


def _pack_symmetric(matrix: Array) -> Array:
    i, j = _upper_indices(matrix.shape[0])
    return matrix[i, j].copy()


def _unpack_symmetric(parameters: Array, size: int) -> Array:
    i, j = _upper_indices(size)
    matrix = np.zeros((size, size), dtype=float)
    matrix[i, j] = parameters
    matrix[j, i] = parameters
    return matrix


def _quadratic_features(vector: Array) -> Array:
    i, j = _upper_indices(vector.size)
    features = vector[i] * vector[j]
    features[i == j] *= 0.5
    return features


class IntegralRLCritic:
    """Affine quadratic Q critic over [normalized state; 1; action]."""

    def __init__(
        self,
        learning: LearningParams,
        initial_gain: Array,
        initial_value_matrix: Array,
        params: UAVParams,
    ) -> None:
        self.learning = learning
        self.params = params
        self.state_size = 12
        self.action_size = 3
        self.affine_state_size = self.state_size + 1
        self.joint_size = self.affine_state_size + self.action_size

        state_scaler = np.diag(learning.state_scale)
        action_scaler = np.diag(learning.action_scale)
        a, b = augmented_nominal_dynamics(params, learning)
        q = learning.state_cost * learning.dt
        r = learning.action_cost * learning.dt
        gamma = float(np.exp(-learning.discount_rate * learning.dt))

        # Exact optimal discrete Q function:
        # Q*(z,u) = l(z,u) + gamma V*(Az+Bu) = 0.5 [z;u]' H [z;u].
        physical_xx = 2.0 * (q + gamma * a.T @ initial_value_matrix @ a)
        physical_xu = 2.0 * gamma * a.T @ initial_value_matrix @ b
        physical_uu = 2.0 * (r + gamma * b.T @ initial_value_matrix @ b)

        hessian = np.zeros((self.joint_size, self.joint_size), dtype=float)
        split = self.affine_state_size
        hessian[: self.state_size, : self.state_size] = (
            state_scaler.T @ physical_xx @ state_scaler
        )
        hessian[: self.state_size, split:] = (
            state_scaler.T @ physical_xu @ action_scaler
        )
        hessian[split:, : self.state_size] = hessian[
            : self.state_size, split:
        ].T
        hessian[split:, split:] = action_scaler.T @ physical_uu @ action_scaler

        self.hessian = self._project_action_block(0.5 * (hessian + hessian.T))
        self.initial_hessian = self.hessian.copy()
        self.last_valid_hessian = self.hessian.copy()
        self.feature_history: deque[Array] = deque(
            maxlen=learning.excitation_window
        )
        self.update_calls = 0
        self.cached_rank = 0
        self.cached_min_singular = 0.0

    def _state_feature(self, state: Array) -> Array:
        normalized = np.asarray(state, dtype=float) / self.learning.state_scale
        return np.concatenate([normalized, np.ones(1)])

    def _joint_feature(self, state: Array, action: Array) -> Array:
        normalized_action = np.asarray(action, dtype=float) / self.learning.action_scale
        return np.concatenate([self._state_feature(state), normalized_action])

    def phi(self, state: Array, action: Array) -> Array:
        return _quadratic_features(self._joint_feature(state, action))

    def q_value(self, state: Array, action: Array) -> float:
        joint = self._joint_feature(state, action)
        return 0.5 * float(joint.T @ self.hessian @ joint)

    def _action_block_metrics(self, hessian: Optional[Array] = None) -> tuple[float, float]:
        matrix = self.hessian if hessian is None else hessian
        split = self.affine_state_size
        block = matrix[split:, split:]
        eigenvalues = np.linalg.eigvalsh(block)
        minimum = float(np.min(eigenvalues))
        condition = float(np.max(eigenvalues) / max(minimum, 1e-15))
        return minimum, condition

    def _project_action_block(self, hessian: Array) -> Array:
        hessian = 0.5 * (hessian + hessian.T)
        split = self.affine_state_size
        block = 0.5 * (hessian[split:, split:] + hessian[split:, split:].T)
        eigenvalues, eigenvectors = np.linalg.eigh(block)
        eigenvalues = np.clip(
            eigenvalues,
            self.learning.min_action_hessian_eigenvalue,
            self.learning.max_action_hessian_eigenvalue,
        )
        maximum = float(np.max(eigenvalues))
        conditional_minimum = maximum / self.learning.max_action_hessian_condition
        eigenvalues = np.maximum(
            eigenvalues,
            max(self.learning.min_action_hessian_eigenvalue, conditional_minimum),
        )
        hessian[split:, split:] = (
            eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        )
        return 0.5 * (hessian + hessian.T)

    def load_hessian(self, hessian: Array) -> None:
        hessian = np.asarray(hessian, dtype=float)
        expected_shape = (self.joint_size, self.joint_size)
        if hessian.shape != expected_shape or not np.all(np.isfinite(hessian)):
            raise ValueError(
                f"loaded critic Hessian must be finite with shape {expected_shape}"
            )
        self.hessian = self._project_action_block(0.5 * (hessian + hessian.T))
        self.last_valid_hessian = self.hessian.copy()

    def actor_raw(self, state: Array, hessian: Optional[Array] = None) -> Array:
        matrix = self.hessian if hessian is None else np.asarray(hessian, dtype=float)
        state_feature = self._state_feature(state)
        split = self.affine_state_size
        state_action = matrix[:split, split:]
        action_action = matrix[split:, split:]
        normalized_action = -np.linalg.solve(
            action_action, state_action.T @ state_feature
        )
        return self.learning.action_scale * normalized_action

    def initial_actor(self, state: Array) -> Array:
        return self.actor_raw(state, self.initial_hessian)

    def learned_hover_action(self) -> Array:
        return self.actor_raw(np.zeros(self.state_size))

    def _candidate_actor_is_valid(self, hessian: Array, current_state: Array) -> bool:
        try:
            hover_action = self.actor_raw(np.zeros(self.state_size), hessian)
        except np.linalg.LinAlgError:
            return False
        if (
            not np.all(np.isfinite(hover_action))
            or np.any(np.abs(hover_action) > self.learning.max_actor_bias)
        ):
            return False

        probes = [np.zeros(self.state_size), np.asarray(current_state, dtype=float)]
        for index in range(self.state_size):
            probe = np.zeros(self.state_size)
            probe[index] = 0.35 * self.learning.state_scale[index]
            probes.extend([probe, -probe])

        # The probe states intentionally extend beyond the normal closed-loop
        # envelope.  Permit the raw actor to exceed the physical command box;
        # project_action remains the authority that enforces that box.
        relaxed_limit = 2.5 * self.params.acceleration_limit
        for probe in probes:
            try:
                candidate_action = self.actor_raw(probe, hessian)
                initial_action = self.actor_raw(probe, self.initial_hessian)
            except np.linalg.LinAlgError:
                return False
            if not np.all(np.isfinite(candidate_action)):
                return False
            if np.any(np.abs(candidate_action) > relaxed_limit):
                return False
            if np.any(
                np.abs(candidate_action - initial_action)
                > self.learning.max_actor_change
            ):
                return False
        return True

    def _excitation_diagnostics(self) -> tuple[int, float]:
        if not self.feature_history:
            return 0, 0.0
        matrix = np.vstack(self.feature_history)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        normalized = matrix / np.maximum(norms, 1e-12)
        singular_values = np.linalg.svd(normalized, compute_uv=False)
        rank = int(
            np.sum(singular_values > self.learning.excitation_rank_tolerance)
        )
        minimum = (
            float(singular_values[min(rank - 1, singular_values.size - 1)])
            if rank
            else 0.0
        )
        return rank, minimum

    def update(
        self,
        state_now: Array,
        action_now: Array,
        state_old: Array,
        action_old: Array,
        discounted_integral_cost: float,
        horizon: float,
    ) -> CriticDiagnostics:
        discount = float(np.exp(-self.learning.discount_rate * horizon))
        feature_increment = (
            discount * self.phi(state_now, action_now)
            - self.phi(state_old, action_old)
        )
        increment_norm = float(np.linalg.norm(feature_increment))
        self.feature_history.append(feature_increment.copy())
        self.update_calls += 1

        if (
            self.update_calls % self.learning.excitation_check_every == 0
            or len(self.feature_history) == self.learning.excitation_min_samples
        ):
            self.cached_rank, self.cached_min_singular = self._excitation_diagnostics()

        minimum, condition = self._action_block_metrics()
        diagnostics = CriticDiagnostics(
            excitation_rank=self.cached_rank,
            excitation_min_singular=self.cached_min_singular,
            action_hessian_min_eigenvalue=minimum,
            action_hessian_condition=condition,
        )
        if increment_norm < self.learning.min_feature_increment_norm:
            diagnostics.reason = "feature_increment_too_small"
            return diagnostics
        if len(self.feature_history) < self.learning.excitation_min_samples:
            diagnostics.reason = "excitation_warmup"
            return diagnostics
        if self.cached_rank < self.learning.excitation_min_rank:
            diagnostics.reason = "insufficient_excitation_rank"
            return diagnostics

        parameters = _pack_symmetric(self.hessian)
        bellman_error = float(
            parameters @ feature_increment + discounted_integral_cost
        )
        denominator = (1.0 + feature_increment @ feature_increment) ** 2
        step = (
            -self.learning.critic_step_size
            * feature_increment
            * bellman_error
            / denominator
        )
        step_norm = float(np.linalg.norm(step))
        if step_norm > self.learning.max_critic_step_norm:
            step *= self.learning.max_critic_step_norm / max(step_norm, 1e-15)
            step_norm = self.learning.max_critic_step_norm

        candidate = _unpack_symmetric(parameters + step, self.joint_size)
        candidate = np.clip(
            candidate,
            -self.learning.max_abs_hessian_entry,
            self.learning.max_abs_hessian_entry,
        )
        candidate = self._project_action_block(candidate)
        candidate_minimum, candidate_condition = self._action_block_metrics(candidate)
        valid = bool(
            np.all(np.isfinite(candidate))
            and candidate_minimum
            >= self.learning.min_action_hessian_eigenvalue * (1.0 - 1e-8)
            and candidate_condition
            <= self.learning.max_action_hessian_condition * (1.0 + 1e-8)
        )
        rejection_reason = "invalid_action_hessian"
        if valid:
            valid = self._candidate_actor_is_valid(candidate, state_now)
            rejection_reason = "actor_trust_check_failed"

        diagnostics.bellman_error = bellman_error
        diagnostics.update_step_norm = step_norm
        if valid:
            self.hessian = candidate
            self.last_valid_hessian = candidate.copy()
            diagnostics.updated = True
            diagnostics.reason = "accepted"
        else:
            self.hessian = self.last_valid_hessian.copy()
            diagnostics.rollback = True
            diagnostics.reason = rejection_reason

        (
            diagnostics.action_hessian_min_eigenvalue,
            diagnostics.action_hessian_condition,
        ) = self._action_block_metrics()
        return diagnostics


def running_cost(state: Array, action: Array, learning: LearningParams) -> float:
    state = np.asarray(state, dtype=float)
    action = np.asarray(action, dtype=float)
    return float(
        state.T @ learning.state_cost @ state
        + action.T @ learning.action_cost @ action
    )


def physical_running_cost(
    state: Array, action: Array, learning: LearningParams
) -> float:
    """Physical tracking/control cost used for method comparisons.

    Integrated position error and previous action are controller/Markov states,
    not physical outcomes. They remain in the critic's shaping cost but are
    excluded from the primary evaluation cost.
    """

    physical_state = np.asarray(state[:6], dtype=float)
    action = np.asarray(action, dtype=float)
    return float(
        physical_state.T @ learning.state_cost[:6, :6] @ physical_state
        + action.T @ learning.action_cost @ action
    )


def discounted_bellman_oracle_residual(
    state: Array,
    action: Array,
    params: UAVParams,
    learning: LearningParams,
    value_matrix: Array,
    critic: IntegralRLCritic,
) -> float:
    """One-step nominal Bellman residual for initializer verification."""

    a, b = augmented_nominal_dynamics(params, learning)
    next_state = a @ np.asarray(state, dtype=float) + b @ np.asarray(
        action, dtype=float
    )
    gamma = float(np.exp(-learning.discount_rate * learning.dt))
    target = (
        learning.dt * running_cost(state, action, learning)
        + gamma * float(next_state.T @ value_matrix @ next_state)
    )
    return float(critic.q_value(state, action) - target)


def obstacle_barrier(position: Array, obstacle: Obstacle) -> float:
    displacement = np.asarray(position, dtype=float) - obstacle.center
    return float(displacement @ displacement - obstacle.effective_radius**2)


class HOCBFSafetyFilter:
    """Hard relative-degree-two spherical-obstacle HOCBF projection."""

    def __init__(self, params: UAVParams, learning: LearningParams) -> None:
        self.params = params
        self.learning = learning

    def _dynamic_bounds(self, previous_action: Array) -> tuple[Array, Array]:
        lower, upper = action_bounds(self.params)
        delta = self.params.acceleration_rate_limit * self.learning.dt
        lower = np.maximum(lower, np.asarray(previous_action, dtype=float) - delta)
        upper = np.minimum(upper, np.asarray(previous_action, dtype=float) + delta)
        return lower, upper

    def _constraints(
        self, state: Array, obstacles: Sequence[Obstacle]
    ) -> tuple[Array, Array, Array]:
        position = np.asarray(state[:3], dtype=float)
        velocity = np.asarray(state[3:], dtype=float)
        rows: list[Array] = []
        bounds: list[float] = []
        barriers: list[float] = []
        alpha_1 = self.learning.hocbf_alpha_1
        alpha_2 = self.learning.hocbf_alpha_2
        drift_acceleration = (
            -self.params.actual_drag * velocity + self.params.wind_acceleration
        )

        for obstacle in obstacles:
            displacement = position - obstacle.center
            h = obstacle_barrier(position, obstacle)
            h_dot = 2.0 * float(displacement @ velocity)
            uncontrolled = (
                2.0 * float(velocity @ velocity)
                + 2.0 * float(displacement @ drift_acceleration)
                + (alpha_1 + alpha_2) * h_dot
                + alpha_1 * alpha_2 * h
            )
            row = 2.0 * displacement * self.params.control_effectiveness
            lower_bound = self.learning.hocbf_robust_margin - uncontrolled
            rows.append(row)
            bounds.append(float(lower_bound))
            barriers.append(h)

        if not rows:
            return np.zeros((0, 3)), np.zeros(0), np.zeros(0)
        return np.vstack(rows), np.asarray(bounds), np.asarray(barriers)

    def _emergency_action(self, velocity: Array, previous_action: Array) -> Array:
        desired = -1.5 * np.asarray(velocity, dtype=float)
        emergency, _ = project_action(
            desired, previous_action, self.params, self.learning
        )
        return emergency

    def filter(
        self,
        state: Array,
        nominal_action: Array,
        previous_action: Array,
        obstacles: Sequence[Obstacle],
    ) -> tuple[Array, SafetyDiagnostics]:
        start = perf_counter()
        diagnostics = SafetyDiagnostics()
        lower, upper = self._dynamic_bounds(previous_action)
        nominal = np.clip(np.asarray(nominal_action, dtype=float), lower, upper)
        matrix, constraint_lower, barriers = self._constraints(state, obstacles)
        diagnostics.min_h = float(np.min(barriers)) if barriers.size else np.nan

        if matrix.shape[0] == 0:
            diagnostics.status = "no_constraints"
            diagnostics.solve_time_ms = 1000.0 * (perf_counter() - start)
            diagnostics.min_constraint_residual = np.nan
            return nominal, diagnostics

        nominal_residual = matrix @ nominal - constraint_lower
        if np.min(nominal_residual) >= -self.learning.qp_feasibility_tolerance:
            diagnostics.status = "nominal_feasible"
            diagnostics.solve_time_ms = 1000.0 * (perf_counter() - start)
            diagnostics.min_constraint_residual = float(np.min(nominal_residual))
            diagnostics.deadline_missed = (
                diagnostics.solve_time_ms > self.learning.qp_deadline_ms
            )
            return nominal, diagnostics

        scale = self.learning.action_scale

        def objective(action: Array) -> float:
            difference = (action - nominal) / scale
            return 0.5 * float(difference @ difference)

        def jacobian(action: Array) -> Array:
            return (action - nominal) / (scale * scale)

        constraints = LinearConstraint(
            matrix,
            lb=constraint_lower,
            ub=np.full(constraint_lower.shape, np.inf),
        )
        result = minimize(
            objective,
            x0=nominal,
            jac=jacobian,
            method="SLSQP",
            bounds=Bounds(lower, upper),
            constraints=(constraints,),
            options={"ftol": 1e-11, "maxiter": 100, "disp": False},
        )

        diagnostics.solve_time_ms = 1000.0 * (perf_counter() - start)
        diagnostics.deadline_missed = (
            diagnostics.solve_time_ms > self.learning.qp_deadline_ms
        )
        candidate = np.asarray(result.x, dtype=float)
        residual = matrix @ candidate - constraint_lower
        feasible = bool(
            result.success
            and np.all(np.isfinite(candidate))
            and np.all(candidate >= lower - 1e-8)
            and np.all(candidate <= upper + 1e-8)
            and np.min(residual) >= -self.learning.qp_feasibility_tolerance
        )
        if feasible:
            diagnostics.status = "solved"
            diagnostics.min_constraint_residual = float(np.min(residual))
            diagnostics.intervention_norm_normalized = float(
                np.linalg.norm((candidate - nominal) / scale)
            )
            return candidate, diagnostics

        fallback = self._emergency_action(state[3:], previous_action)
        fallback_residual = matrix @ fallback - constraint_lower
        diagnostics.status = "fallback"
        diagnostics.fallback_used = True
        diagnostics.reason = str(result.message)
        diagnostics.min_constraint_residual = float(np.min(fallback_residual))
        diagnostics.intervention_norm_normalized = float(
            np.linalg.norm((fallback - nominal) / scale)
        )
        return fallback, diagnostics


def _discounted_window_cost(
    costs: list[float], start: int, end: int, learning: LearningParams
) -> float:
    segment = np.asarray(costs[start:end], dtype=float)
    ages = np.arange(segment.size, dtype=float) * learning.dt
    weights = np.exp(-learning.discount_rate * ages)
    return float(np.sum(weights * segment) * learning.dt)


def build_bellman_replay_dataset(
    results: Sequence[SimulationResult],
) -> BellmanReplayDataset:
    """Build applied-action Integral Bellman equations from completed episodes."""

    if not results:
        raise ValueError("at least one simulation result is required")
    learning = results[0].learning
    gain, value = local_lqi_design(results[0].params, learning)
    feature_critic = IntegralRLCritic(
        learning, gain, value, results[0].params
    )
    features: list[Array] = []
    targets: list[float] = []
    episode_ids: list[int] = []

    for episode_id, result in enumerate(results):
        if result.learning.state_scale.shape != learning.state_scale.shape:
            raise ValueError("all replay episodes must use the same learner schema")
        window_steps = max(1, int(round(learning.window / learning.dt)))
        gamma = float(
            np.exp(-learning.discount_rate * window_steps * learning.dt)
        )
        for step in range(window_steps, result.states.shape[0], learning.learn_every):
            start = step - window_steps
            integral_cost = _discounted_window_cost(
                result.costs, start, step, learning
            )
            sigma = (
                gamma
                * feature_critic.phi(
                    result.learner_states[step], result.actions_applied[step]
                )
                - feature_critic.phi(
                    result.learner_states[start], result.actions_applied[start]
                )
            )
            features.append(sigma)
            targets.append(-integral_cost)
            episode_ids.append(episode_id)

    return BellmanReplayDataset(
        feature_increments=np.vstack(features),
        targets=np.asarray(targets, dtype=float),
        episode_ids=np.asarray(episode_ids, dtype=int),
    )


def collect_randomized_replay(
    seeds: Sequence[int],
    *,
    duration: float = 8.0,
    learning: Optional[LearningParams] = None,
) -> tuple[list[SimulationResult], BellmanReplayDataset]:
    """Collect frozen-LQI exploratory episodes from randomized development cases."""

    learning = LearningParams() if learning is None else learning
    behavior_learning = replace(
        learning,
        exploration_time=duration,
        learned_actor_start_time=duration + learning.dt,
    )
    results: list[SimulationResult] = []
    for seed in seeds:
        params, scenario = randomized_tracking_case(int(seed))
        results.append(
            simulate(
                duration=duration,
                training=True,
                exploration=True,
                safety_enabled=False,
                critic_updates_enabled=False,
                seed=int(seed),
                params=params,
                learning=behavior_learning,
                scenario=scenario,
            )
        )
    return results, build_bellman_replay_dataset(results)


def fit_replay_critic(
    dataset: BellmanReplayDataset,
    params: UAVParams,
    learning: LearningParams,
    *,
    ridge: float = 1.0,
    validation_fraction: float = 0.2,
) -> ReplayFitResult:
    """Fit a regularized quadratic critic around the LQI prior.

    Validation episodes are never used in the fit. This function reports a
    candidate; it does not authorize deployment or replace the validation
    rollout gate.
    """

    if ridge <= 0.0:
        raise ValueError("ridge must be positive")
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must lie between 0 and 0.5")

    gain, value = local_lqi_design(params, learning)
    critic = IntegralRLCritic(learning, gain, value, params)
    prior_parameters = _pack_symmetric(critic.initial_hessian)
    episode_count = int(np.max(dataset.episode_ids)) + 1
    if episode_count >= 2:
        validation_count = max(1, int(np.ceil(validation_fraction * episode_count)))
        validation_start = episode_count - validation_count
        validation_mask = dataset.episode_ids >= validation_start
    else:
        validation_mask = np.arange(dataset.sample_count) % 5 == 0
    training_mask = ~validation_mask
    x_train = dataset.feature_increments[training_mask]
    y_train = dataset.targets[training_mask]
    x_validation = dataset.feature_increments[validation_mask]
    y_validation = dataset.targets[validation_mask]
    if x_train.shape[0] < x_train.shape[1]:
        raise ValueError("replay training set has fewer rows than critic parameters")

    column_scale = np.maximum(np.linalg.norm(x_train, axis=0), 1e-10)
    scaled_x = x_train / column_scale
    scaled_prior = prior_parameters * column_scale
    augmented_x = np.vstack(
        [scaled_x, np.sqrt(ridge) * np.eye(scaled_x.shape[1])]
    )
    augmented_y = np.concatenate(
        [y_train, np.sqrt(ridge) * scaled_prior]
    )
    scaled_parameters = np.linalg.lstsq(
        augmented_x, augmented_y, rcond=None
    )[0]
    parameters = scaled_parameters / column_scale
    candidate = _unpack_symmetric(parameters, critic.joint_size)
    candidate = critic._project_action_block(candidate)
    projected_parameters = _pack_symmetric(candidate)
    actor_valid = critic._candidate_actor_is_valid(candidate, np.zeros(critic.state_size))

    def rms(x: Array, y: Array, theta: Array) -> float:
        return float(np.sqrt(np.mean((x @ theta - y) ** 2)))

    normalized_condition = float(np.linalg.cond(scaled_x))
    diagnostics = ReplayDiagnostics(
        sample_count=dataset.sample_count,
        feature_count=int(dataset.feature_increments.shape[1]),
        rank=int(np.linalg.matrix_rank(scaled_x)),
        condition_number=normalized_condition,
        prior_train_rms=rms(x_train, y_train, prior_parameters),
        prior_validation_rms=rms(x_validation, y_validation, prior_parameters),
        fitted_train_rms=rms(x_train, y_train, projected_parameters),
        fitted_validation_rms=rms(x_validation, y_validation, projected_parameters),
        actor_valid=actor_valid,
        ridge=float(ridge),
    )
    return ReplayFitResult(hessian=candidate, diagnostics=diagnostics)


def build_one_step_replay_dataset(
    results: Sequence[SimulationResult],
) -> OneStepReplayDataset:
    """Build applied-action one-step transitions for fitted Q iteration."""

    if not results:
        raise ValueError("at least one simulation result is required")
    states: list[Array] = []
    actions: list[Array] = []
    next_states: list[Array] = []
    learning_costs: list[Array] = []
    physical_costs: list[Array] = []
    episode_ids: list[Array] = []
    for episode_id, result in enumerate(results):
        count = result.states.shape[0] - 1
        if count <= 0:
            continue
        states.append(result.learner_states[:-1])
        actions.append(result.actions_applied[:-1])
        next_states.append(result.learner_states[1:])
        learning_costs.append(result.costs[:-1] * result.learning.dt)
        physical_costs.append(result.physical_costs[:-1] * result.learning.dt)
        episode_ids.append(np.full(count, episode_id, dtype=int))
    if not states:
        raise ValueError("replay episodes contain no transitions")
    return OneStepReplayDataset(
        states=np.vstack(states),
        actions=np.vstack(actions),
        next_states=np.vstack(next_states),
        learning_stage_costs=np.concatenate(learning_costs),
        physical_stage_costs=np.concatenate(physical_costs),
        episode_ids=np.concatenate(episode_ids),
    )


def collect_fixed_case_replay(
    seeds: Sequence[int],
    *,
    duration: float = 8.0,
    params: Optional[UAVParams] = None,
    learning: Optional[LearningParams] = None,
    scenario: Optional[Scenario] = None,
) -> tuple[list[SimulationResult], OneStepReplayDataset]:
    """Collect frozen-LQI exploratory episodes for one fixed plant/task case."""

    params = UAVParams() if params is None else params
    learning = LearningParams() if learning is None else learning
    scenario = default_tracking_scenario() if scenario is None else scenario
    behavior_learning = replace(
        learning,
        exploration_time=duration,
        learned_actor_start_time=duration + learning.dt,
    )
    results = [
        simulate(
            duration=duration,
            training=True,
            exploration=True,
            safety_enabled=False,
            critic_updates_enabled=False,
            seed=int(seed),
            params=params,
            learning=behavior_learning,
            scenario=scenario,
        )
        for seed in seeds
    ]
    return results, build_one_step_replay_dataset(results)


def fit_fitted_q_critic(
    dataset: OneStepReplayDataset,
    params: UAVParams,
    learning: LearningParams,
    *,
    ridge: float = 100.0,
    iterations: int = 6,
    validation_fraction: float = 0.2,
    cost_kind: str = "physical",
) -> FittedQResult:
    """Run regularized fitted Q iteration on applied-action transitions.

    The next action is the bounded greedy action from the previous iterate.
    Candidate Hessians are projected and blended back toward the exact LQI
    prior until the actor trust checks pass. A separate rollout gate is still
    required before deployment.
    """

    if ridge <= 0.0:
        raise ValueError("ridge must be positive")
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must lie between 0 and 0.5")
    if cost_kind not in {"physical", "learning"}:
        raise ValueError("cost_kind must be 'physical' or 'learning'")

    gain, value = local_lqi_design(params, learning)
    prior = IntegralRLCritic(learning, gain, value, params)
    prior_hessian = prior.initial_hessian.copy()
    prior_parameters = _pack_symmetric(prior_hessian)
    feature_matrix = np.vstack(
        [prior.phi(state, action) for state, action in zip(dataset.states, dataset.actions)]
    )
    episode_count = int(np.max(dataset.episode_ids)) + 1
    if episode_count >= 2:
        validation_count = max(1, int(np.ceil(validation_fraction * episode_count)))
        validation_start = episode_count - validation_count
        validation_mask = dataset.episode_ids >= validation_start
    else:
        validation_mask = np.arange(dataset.sample_count) % 5 == 0
    training_mask = ~validation_mask
    x_train = feature_matrix[training_mask]
    x_validation = feature_matrix[validation_mask]
    if x_train.shape[0] < x_train.shape[1]:
        raise ValueError("fitted-Q training set has fewer rows than critic parameters")

    stage_costs = (
        dataset.physical_stage_costs
        if cost_kind == "physical"
        else dataset.learning_stage_costs
    )
    column_scale = np.maximum(np.linalg.norm(x_train, axis=0), 1e-10)
    scaled_x = x_train / column_scale
    scaled_prior = prior_parameters * column_scale
    gamma = float(np.exp(-learning.discount_rate * learning.dt))
    current_hessian = prior_hessian.copy()
    accepted_blend = 0.0

    def greedy_q_values(hessian: Array, states: Array) -> Array:
        critic = IntegralRLCritic(learning, gain, value, params)
        critic.load_hessian(hessian)
        values = np.zeros(states.shape[0])
        for index, state in enumerate(states):
            raw_action = critic.actor_raw(state)
            bounded_action, _ = project_action(
                raw_action, state[9:12], params, learning
            )
            values[index] = critic.q_value(state, bounded_action)
        return values

    for _ in range(iterations):
        next_q = greedy_q_values(current_hessian, dataset.next_states)
        targets = stage_costs + gamma * next_q
        y_train = targets[training_mask]
        augmented_x = np.vstack(
            [scaled_x, np.sqrt(ridge) * np.eye(scaled_x.shape[1])]
        )
        augmented_y = np.concatenate(
            [y_train, np.sqrt(ridge) * scaled_prior]
        )
        scaled_parameters = np.linalg.lstsq(
            augmented_x, augmented_y, rcond=None
        )[0]
        parameters = scaled_parameters / column_scale
        raw_candidate = _unpack_symmetric(parameters, prior.joint_size)
        raw_candidate = prior._project_action_block(raw_candidate)

        chosen: Optional[Array] = None
        for blend in (1.0, 0.5, 0.25, 0.10, 0.05, 0.02, 0.01):
            candidate = (
                (1.0 - blend) * prior_hessian + blend * raw_candidate
            )
            candidate = prior._project_action_block(candidate)
            if prior._candidate_actor_is_valid(candidate, np.zeros(prior.state_size)):
                chosen = candidate
                accepted_blend = blend
                break
        if chosen is None:
            current_hessian = prior_hessian.copy()
            accepted_blend = 0.0
            break
        current_hessian = chosen

    final_next_q = greedy_q_values(current_hessian, dataset.next_states)
    final_targets = stage_costs + gamma * final_next_q
    final_parameters = _pack_symmetric(current_hessian)

    def rms(mask: Array) -> float:
        residual = feature_matrix[mask] @ final_parameters - final_targets[mask]
        return float(np.sqrt(np.mean(residual**2)))

    diagnostics = FittedQDiagnostics(
        sample_count=dataset.sample_count,
        feature_count=int(feature_matrix.shape[1]),
        rank=int(np.linalg.matrix_rank(scaled_x)),
        condition_number=float(np.linalg.cond(scaled_x)),
        iterations=int(iterations),
        ridge=float(ridge),
        cost_kind=cost_kind,
        accepted_blend=float(accepted_blend),
        train_td_rms=rms(training_mask),
        validation_td_rms=rms(validation_mask),
        actor_valid=prior._candidate_actor_is_valid(
            current_hessian, np.zeros(prior.state_size)
        ),
    )
    return FittedQResult(hessian=current_hessian, diagnostics=diagnostics)


def validate_policy_blend(
    candidate_hessian: Array,
    validation_cases: Sequence[tuple[UAVParams, Scenario]],
    learning: LearningParams,
    *,
    duration: float = 20.0,
    maximum_case_regression_percent: float = 0.5,
) -> PolicyValidationResult:
    """Select a candidate/LQI blend using frozen rollout validation cases."""

    if not validation_cases:
        raise ValueError("at least one validation case is required")
    nominal_params = UAVParams()
    gain, value = local_lqi_design(nominal_params, learning)
    prior_hessian = IntegralRLCritic(
        learning, gain, value, nominal_params
    ).initial_hessian
    feasible: list[tuple[float, float, float, Array, Array]] = []
    for blend in (0.0, 0.25, 0.50, 0.75, 1.0):
        hessian = (1.0 - blend) * prior_hessian + blend * candidate_hessian
        deltas: list[float] = []
        for params, scenario in validation_cases:
            baseline = analyze_results(
                simulate(
                    duration=duration,
                    training=False,
                    exploration=False,
                    safety_enabled=False,
                    params=params,
                    learning=learning,
                    scenario=scenario,
                )
            )["integral_physical_cost"]
            candidate = analyze_results(
                simulate(
                    duration=duration,
                    training=False,
                    exploration=False,
                    safety_enabled=False,
                    params=params,
                    learning=learning,
                    scenario=scenario,
                    initial_critic_hessian=hessian,
                )
            )["integral_physical_cost"]
            deltas.append(100.0 * (candidate / baseline - 1.0))
        delta_array = np.asarray(deltas, dtype=float)
        worst = float(np.max(delta_array))
        mean = float(np.mean(delta_array))
        if worst <= maximum_case_regression_percent:
            feasible.append((mean, worst, blend, hessian, delta_array))

    if not feasible:
        return PolicyValidationResult(
            hessian=prior_hessian,
            chosen_blend=0.0,
            mean_delta_percent=0.0,
            worst_delta_percent=0.0,
            case_deltas_percent=np.zeros(len(validation_cases)),
            accepted=False,
        )
    chosen = min(feasible, key=lambda item: item[0])
    accepted = bool(chosen[2] > 0.0 and chosen[0] < 0.0)
    if not accepted:
        chosen = (0.0, 0.0, 0.0, prior_hessian, np.zeros(len(validation_cases)))
    return PolicyValidationResult(
        hessian=chosen[3],
        chosen_blend=float(chosen[2]),
        mean_delta_percent=float(chosen[0]),
        worst_delta_percent=float(chosen[1]),
        case_deltas_percent=np.asarray(chosen[4], dtype=float),
        accepted=accepted,
    )


def run_fitted_q_development_pilot(
    *,
    first_seed: int = 0,
    episode_count: int = 20,
    collection_duration: float = 8.0,
    evaluation_duration: float = 20.0,
) -> tuple[FittedQResult, PolicyValidationResult]:
    """Run one bounded randomized fitted-Q development pilot."""

    if episode_count < 5:
        raise ValueError("episode_count must be at least five")
    learning = LearningParams()
    seeds = list(range(first_seed, first_seed + episode_count))
    results, _ = collect_randomized_replay(
        seeds, duration=collection_duration, learning=learning
    )
    dataset = build_one_step_replay_dataset(results)
    fit = fit_fitted_q_critic(
        dataset,
        UAVParams(),
        learning,
        ridge=100.0,
        iterations=6,
        validation_fraction=0.2,
        cost_kind="physical",
    )
    validation_count = max(1, int(np.ceil(0.2 * episode_count)))
    validation_cases = [
        randomized_tracking_case(seed) for seed in seeds[-validation_count:]
    ]
    validation = validate_policy_blend(
        fit.hessian,
        validation_cases,
        learning,
        duration=evaluation_duration,
    )
    return fit, validation


def simulate(
    duration: float = 14.0,
    *,
    training: bool = True,
    exploration: bool = True,
    safety_enabled: bool = True,
    critic_updates_enabled: bool = True,
    seed: int = 4,
    params: Optional[UAVParams] = None,
    learning: Optional[LearningParams] = None,
    scenario: Optional[Scenario] = None,
    initial_critic_hessian: Optional[Array] = None,
) -> SimulationResult:
    """Run one single-UAV simulation."""

    params = UAVParams() if params is None else params
    learning = LearningParams() if learning is None else learning
    scenario = default_tracking_scenario() if scenario is None else scenario
    if duration <= 0.0:
        raise ValueError("duration must be positive")

    initial_gain, initial_value = local_lqi_design(params, learning)
    critic = IntegralRLCritic(learning, initial_gain, initial_value, params)
    if initial_critic_hessian is not None:
        critic.load_hessian(initial_critic_hessian)
    safety_filter = HOCBFSafetyFilter(params, learning)

    steps = int(round(duration / learning.dt))
    window_steps = max(1, int(round(learning.window / learning.dt)))
    obstacle_count = len(scenario.obstacles)

    states = np.zeros((steps, 6))
    references = np.zeros((steps, 6))
    integral_errors = np.zeros((steps, 3))
    waypoint_indices = np.zeros(steps, dtype=int)
    learner_states = np.zeros((steps, 12))
    actions_raw = np.zeros((steps, 3))
    actions_nominal = np.zeros((steps, 3))
    actions_applied = np.zeros((steps, 3))
    costs = np.zeros(steps)
    physical_costs = np.zeros(steps)
    bellman_errors = np.full(steps, np.nan)
    critic_updated = np.zeros(steps, dtype=bool)
    critic_rollback = np.zeros(steps, dtype=bool)
    critic_reasons = np.full(steps, "not_attempted", dtype=object)
    excitation_rank = np.zeros(steps, dtype=int)
    excitation_min_singular = np.zeros(steps)
    action_hessian_min_eigenvalue = np.full(steps, np.nan)
    action_hessian_condition = np.full(steps, np.nan)
    safety_intervention = np.zeros(steps)
    safety_solve_ms = np.zeros(steps)
    safety_fallback = np.zeros(steps, dtype=bool)
    safety_deadline_miss = np.zeros(steps, dtype=bool)
    safety_constraint_residual = np.full(steps, np.nan)
    barrier_values = np.full((steps, obstacle_count), np.nan)
    action_projected = np.zeros(steps, dtype=bool)

    state = np.concatenate([scenario.initial_position, scenario.initial_velocity])
    target_positions = [waypoint.copy() for waypoint in scenario.waypoints]
    target_positions.append(scenario.goal_position.copy())
    target_index = 0
    integrated_position_error = np.zeros(3)
    previous_nominal = np.zeros(3)
    previous_applied = np.zeros(3)
    state_history: list[Array] = []
    action_history: list[Array] = []
    cost_history: list[float] = []
    rng = np.random.default_rng(seed)
    explorer = BandLimitedExplorer(learning, rng)

    for step in range(steps):
        time = step * learning.dt
        target_position = target_positions[target_index]
        if (
            target_index < len(target_positions) - 1
            and np.linalg.norm(state[:3] - target_position)
            <= scenario.waypoint_tolerance
        ):
            target_index += 1
            target_position = target_positions[target_index]
            # A waypoint change defines a new servo task. Resetting the
            # integrator avoids carrying the old target's memory into it.
            integrated_position_error.fill(0.0)

        current_reference = reference_state(scenario, target_position)
        z = learner_state(
            state,
            target_position,
            integrated_position_error,
            previous_applied,
        )
        learned_raw = critic.actor_raw(z)
        if training:
            initial_raw = critic.initial_actor(z)
            blend = float(
                np.clip(
                    (time - learning.learned_actor_start_time)
                    / max(learning.learned_actor_blend_time, learning.dt),
                    0.0,
                    1.0,
                )
            )
            raw = (1.0 - blend) * initial_raw + blend * learned_raw
        else:
            raw = learned_raw
        if training and exploration and time < learning.exploration_time:
            raw = raw + explorer.sample()

        nominal, projected = project_action(
            raw, previous_nominal, params, learning
        )
        previous_nominal = nominal.copy()
        if safety_enabled:
            applied, safety_diagnostics = safety_filter.filter(
                state, nominal, previous_applied, scenario.obstacles
            )
        else:
            applied = nominal.copy()
            matrix, lower, barriers = safety_filter._constraints(
                state, scenario.obstacles
            )
            residual = matrix @ applied - lower if matrix.size else np.zeros(0)
            safety_diagnostics = SafetyDiagnostics(
                status="disabled",
                min_h=float(np.min(barriers)) if barriers.size else np.nan,
                min_constraint_residual=float(np.min(residual))
                if residual.size
                else np.nan,
            )

        cost = running_cost(z, applied, learning)
        physical_cost = physical_running_cost(z, applied, learning)
        states[step] = state
        references[step] = current_reference
        integral_errors[step] = integrated_position_error
        waypoint_indices[step] = target_index
        learner_states[step] = z
        actions_raw[step] = raw
        actions_nominal[step] = nominal
        actions_applied[step] = applied
        costs[step] = cost
        physical_costs[step] = physical_cost
        action_projected[step] = projected
        safety_intervention[step] = safety_diagnostics.intervention_norm_normalized
        safety_solve_ms[step] = safety_diagnostics.solve_time_ms
        safety_fallback[step] = safety_diagnostics.fallback_used
        safety_deadline_miss[step] = safety_diagnostics.deadline_missed
        safety_constraint_residual[step] = safety_diagnostics.min_constraint_residual
        for obstacle_index, obstacle in enumerate(scenario.obstacles):
            barrier_values[step, obstacle_index] = obstacle_barrier(
                state[:3], obstacle
            )

        state_history.append(z.copy())
        # Applied-action consistency: this is the only action history supplied
        # to the Integral Bellman update.
        action_history.append(applied.copy())
        cost_history.append(cost)

        if (
            training
            and critic_updates_enabled
            and step >= window_steps
            and step % learning.learn_every == 0
        ):
            start = step - window_steps
            integral_cost = _discounted_window_cost(
                cost_history, start, step, learning
            )
            critic_diagnostics = critic.update(
                state_now=z,
                action_now=applied,
                state_old=state_history[start],
                action_old=action_history[start],
                discounted_integral_cost=integral_cost,
                horizon=window_steps * learning.dt,
            )
            bellman_errors[step] = critic_diagnostics.bellman_error
            critic_updated[step] = critic_diagnostics.updated
            critic_rollback[step] = critic_diagnostics.rollback
            critic_reasons[step] = critic_diagnostics.reason
            excitation_rank[step] = critic_diagnostics.excitation_rank
            excitation_min_singular[step] = (
                critic_diagnostics.excitation_min_singular
            )
            action_hessian_min_eigenvalue[step] = (
                critic_diagnostics.action_hessian_min_eigenvalue
            )
            action_hessian_condition[step] = (
                critic_diagnostics.action_hessian_condition
            )
        else:
            minimum, condition = critic._action_block_metrics()
            action_hessian_min_eigenvalue[step] = minimum
            action_hessian_condition[step] = condition
            if step > 0:
                excitation_rank[step] = excitation_rank[step - 1]
                excitation_min_singular[step] = excitation_min_singular[step - 1]

        position_error_for_integrator = state[:3] - target_position
        previous_applied = applied.copy()
        state = rk4_step(state, applied, learning.dt, params)
        integrated_position_error = np.clip(
            integrated_position_error
            + learning.dt * position_error_for_integrator,
            -learning.integral_error_limit,
            learning.integral_error_limit,
        )
        if not np.all(np.isfinite(state)):
            raise FloatingPointError(f"non-finite UAV state at step {step}")

    return SimulationResult(
        states=states,
        references=references,
        integral_errors=integral_errors,
        waypoint_indices=waypoint_indices,
        learner_states=learner_states,
        actions_raw=actions_raw,
        actions_nominal=actions_nominal,
        actions_applied=actions_applied,
        costs=costs,
        physical_costs=physical_costs,
        bellman_errors=bellman_errors,
        critic_updated=critic_updated,
        critic_rollback=critic_rollback,
        critic_reasons=critic_reasons,
        excitation_rank=excitation_rank,
        excitation_min_singular=excitation_min_singular,
        action_hessian_min_eigenvalue=action_hessian_min_eigenvalue,
        action_hessian_condition=action_hessian_condition,
        safety_intervention=safety_intervention,
        safety_solve_ms=safety_solve_ms,
        safety_fallback=safety_fallback,
        safety_deadline_miss=safety_deadline_miss,
        safety_constraint_residual=safety_constraint_residual,
        barrier_values=barrier_values,
        action_projected=action_projected,
        final_critic_hessian=critic.hessian.copy(),
        learned_hover_action=critic.learned_hover_action(),
        params=params,
        learning=learning,
        scenario=scenario,
        training=training,
        exploration=exploration,
        safety_enabled=safety_enabled,
    )


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if abs(denominator) > 1e-15 else np.nan


def analyze_results(result: SimulationResult) -> dict[str, float]:
    tracking = result.states - reference_state(result.scenario)
    position_error = np.linalg.norm(tracking[:, :3], axis=1)
    velocity_error = np.linalg.norm(tracking[:, 3:], axis=1)
    tail_steps = max(
        1, min(result.states.shape[0], int(round(3.0 / result.learning.dt)))
    )
    finite_bellman = np.abs(
        result.bellman_errors[np.isfinite(result.bellman_errors)]
    )
    if finite_bellman.size >= 2:
        half = max(1, finite_bellman.size // 2)
        bellman_ratio = _safe_ratio(
            float(np.mean(finite_bellman[-half:])),
            float(np.mean(finite_bellman[:half])),
        )
    else:
        bellman_ratio = np.nan
    if result.barrier_values.size:
        minimum_barrier = float(np.nanmin(result.barrier_values))
        unsafe_fraction = float(np.mean(np.any(result.barrier_values < 0.0, axis=1)))
    else:
        minimum_barrier = np.nan
        unsafe_fraction = 0.0
    finite_residual = result.safety_constraint_residual[
        np.isfinite(result.safety_constraint_residual)
    ]

    return {
        "integral_physical_cost": float(
            np.sum(result.physical_costs) * result.learning.dt
        ),
        "integral_learning_cost": float(np.sum(result.costs) * result.learning.dt),
        # Backward-compatible alias. This now intentionally means the physical
        # evaluation cost rather than the augmented critic-shaping cost.
        "integral_tracking_control_cost": float(
            np.sum(result.physical_costs) * result.learning.dt
        ),
        "initial_position_error": float(position_error[0]),
        "final_position_error": float(position_error[-1]),
        "tail_rms_position_error": float(
            np.sqrt(np.mean(position_error[-tail_steps:] ** 2))
        ),
        "tail_rms_velocity_error": float(
            np.sqrt(np.mean(velocity_error[-tail_steps:] ** 2))
        ),
        "final_integral_error_norm": float(
            np.linalg.norm(result.integral_errors[-1])
        ),
        "all_waypoints_completed": float(
            result.waypoint_indices[-1] == len(result.scenario.waypoints)
        ),
        "goal_reached_5cm": float(position_error[-1] <= 0.05),
        "tail_mean_physical_cost": float(
            np.mean(result.physical_costs[-tail_steps:])
        ),
        "tail_mean_learning_cost": float(np.mean(result.costs[-tail_steps:])),
        "bellman_error_late_to_early_ratio": bellman_ratio,
        "critic_update_fraction": float(np.mean(result.critic_updated)),
        "critic_rollback_fraction": float(np.mean(result.critic_rollback)),
        "final_excitation_rank": float(result.excitation_rank[-1]),
        "min_action_hessian_eigenvalue": float(
            np.nanmin(result.action_hessian_min_eigenvalue)
        ),
        "max_action_hessian_condition": float(
            np.nanmax(result.action_hessian_condition)
        ),
        "learned_hover_action_x": float(result.learned_hover_action[0]),
        "learned_hover_action_y": float(result.learned_hover_action[1]),
        "learned_hover_action_z": float(result.learned_hover_action[2]),
        "action_projection_fraction": float(np.mean(result.action_projected)),
        "max_applied_acceleration": float(
            np.max(np.abs(result.actions_applied))
        ),
        "max_speed": float(np.max(np.linalg.norm(result.states[:, 3:], axis=1))),
        "minimum_barrier_h": minimum_barrier,
        "unsafe_region_fraction": unsafe_fraction,
        "filter_intervention_fraction": float(
            np.mean(result.safety_intervention > 1e-9)
        ),
        "mean_filter_intervention_normalized": float(
            np.mean(result.safety_intervention)
        ),
        "minimum_hocbf_constraint_residual": float(np.min(finite_residual))
        if finite_residual.size
        else np.nan,
        "safety_mean_solve_ms": float(np.mean(result.safety_solve_ms)),
        "safety_p99_solve_ms": float(np.quantile(result.safety_solve_ms, 0.99)),
        "safety_max_solve_ms": float(np.max(result.safety_solve_ms)),
        "safety_fallback_fraction": float(np.mean(result.safety_fallback)),
        "safety_deadline_miss_fraction": float(
            np.mean(result.safety_deadline_miss)
        ),
    }


def print_analysis(metrics: dict[str, float], title: str) -> None:
    print(f"\n{title}")
    print("-" * 64)
    for name, value in metrics.items():
        print(f"{name:44s}: {value:.8g}")


def run_development_suite(
    duration: float = 14.0, seed: int = 4
) -> dict[str, SimulationResult]:
    """Run the bounded single-agent development comparisons."""

    baseline = simulate(
        duration=duration,
        training=False,
        exploration=False,
        safety_enabled=True,
        seed=seed,
    )
    training_run = simulate(
        duration=duration,
        training=True,
        exploration=True,
        safety_enabled=True,
        seed=seed,
    )
    learned_evaluation = simulate(
        duration=duration,
        training=False,
        exploration=False,
        safety_enabled=True,
        seed=seed,
        initial_critic_hessian=training_run.final_critic_hessian,
    )
    stress_scenario = obstacle_stress_scenario()
    stress_unfiltered = simulate(
        duration=min(duration, 10.0),
        training=False,
        exploration=False,
        safety_enabled=False,
        seed=seed,
        scenario=stress_scenario,
    )
    stress_filtered = simulate(
        duration=min(duration, 10.0),
        training=False,
        exploration=False,
        safety_enabled=True,
        seed=seed,
        scenario=stress_scenario,
    )
    waypoint_navigation = simulate(
        duration=max(duration, 20.0),
        training=False,
        exploration=False,
        safety_enabled=True,
        seed=seed,
        scenario=obstacle_navigation_scenario(),
    )
    return {
        "frozen_lqi": baseline,
        "online_training": training_run,
        "learned_frozen": learned_evaluation,
        "obstacle_unfiltered": stress_unfiltered,
        "obstacle_filtered": stress_filtered,
        "obstacle_waypoint_navigation": waypoint_navigation,
    }


def plot_results(result: SimulationResult, path: Optional[Path] = None) -> None:
    import matplotlib.pyplot as plt

    time = np.arange(result.states.shape[0]) * result.learning.dt
    tracking = result.states - reference_state(result.scenario)
    figure, axes = plt.subplots(3, 2, figsize=(12, 12))

    axes[0, 0].plot(result.states[:, 0], result.states[:, 1], label="UAV")
    axes[0, 0].plot(
        result.scenario.goal_position[0],
        result.scenario.goal_position[1],
        "x",
        markersize=10,
        label="goal",
    )
    if result.scenario.waypoints:
        waypoint_array = np.vstack(result.scenario.waypoints)
        axes[0, 0].plot(
            waypoint_array[:, 0],
            waypoint_array[:, 1],
            "o",
            label="waypoint",
        )
    for obstacle in result.scenario.obstacles:
        circle = plt.Circle(
            obstacle.center[:2],
            obstacle.effective_radius,
            fill=False,
            color="red",
        )
        axes[0, 0].add_patch(circle)
    axes[0, 0].axis("equal")
    axes[0, 0].set_title("XY trajectory")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(time, tracking[:, :3])
    axes[0, 1].set_title("Position error")
    axes[0, 1].set_ylabel("m")
    axes[0, 1].grid(True)

    axes[1, 0].plot(time, result.actions_nominal, "--")
    axes[1, 0].plot(time, result.actions_applied)
    axes[1, 0].set_title("Nominal and applied acceleration")
    axes[1, 0].set_ylabel("m/s^2")
    axes[1, 0].grid(True)

    axes[1, 1].plot(time, result.physical_costs, label="physical")
    axes[1, 1].plot(time, result.costs, "--", label="learning")
    axes[1, 1].set_title("Running costs")
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    axes[2, 0].plot(time, result.bellman_errors, ".")
    axes[2, 0].set_title("Integral Bellman error")
    axes[2, 0].set_xlabel("time [s]")
    axes[2, 0].grid(True)

    if result.barrier_values.size:
        axes[2, 1].plot(time, result.barrier_values)
        axes[2, 1].axhline(0.0, color="red", linewidth=1)
        axes[2, 1].set_title("Obstacle barrier h")
    else:
        axes[2, 1].plot(time, result.safety_intervention)
        axes[2, 1].set_title("Normalized safety intervention")
    axes[2, 1].set_xlabel("time [s]")
    axes[2, 1].grid(True)

    figure.tight_layout()
    if path is None:
        plt.show()
    else:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150)
        plt.close(figure)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("baseline", "train", "stress", "navigate", "suite", "fitted-q"),
        default="suite",
    )
    parser.add_argument("--duration", type=float, default=14.0)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--plot", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.mode == "fitted-q":
        fit, validation = run_fitted_q_development_pilot(
            first_seed=args.seed,
            collection_duration=args.duration,
        )
        print("\nfitted-Q diagnostics")
        print("-" * 64)
        for name, value in vars(fit.diagnostics).items():
            print(f"{name:44s}: {value}")
        print("\nrollout validation")
        print("-" * 64)
        print(f"accepted                                    : {validation.accepted}")
        print(f"chosen_blend                                : {validation.chosen_blend}")
        print(
            "mean_delta_percent                          : "
            f"{validation.mean_delta_percent:.7g}"
        )
        print(
            "worst_delta_percent                         : "
            f"{validation.worst_delta_percent:.7g}"
        )
        return
    if args.mode == "suite":
        reports = run_development_suite(args.duration, args.seed)
        for name, result in reports.items():
            print_analysis(analyze_results(result), name)
        if args.plot is not None:
            plot_results(reports["learned_frozen"], args.plot)
        return

    if args.mode in ("stress", "navigate"):
        result = simulate(
            duration=args.duration,
            training=False,
            exploration=False,
            safety_enabled=True,
            seed=args.seed,
            scenario=(
                obstacle_stress_scenario()
                if args.mode == "stress"
                else obstacle_navigation_scenario()
            ),
        )
    else:
        training = args.mode == "train"
        result = simulate(
            duration=args.duration,
            training=training,
            exploration=training,
            safety_enabled=True,
            seed=args.seed,
        )
    print_analysis(analyze_results(result), args.mode)
    if args.plot is not None:
        plot_results(result, args.plot)


if __name__ == "__main__":
    main()
