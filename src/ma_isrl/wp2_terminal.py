"""Robust controlled-invariant hover tubes for the WP2 backup redesign.

The terminal controller is deliberately conventional.  Around a fixed safe
anchor it applies measured-state PD acceleration plus the exact hover command.
Each Cartesian axis is certified with a discrete Lyapunov ellipsoid for the RK4
planning model. Bounded process and measurement errors, plus an explicit
RK4-to-exact-zero-order-hold remainder, enter as additive disturbances. The
resulting product set is checked against command, slew, velocity, pairwise,
obstacle, and intersample-position limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigvalsh, solve_discrete_lyapunov

from .single_uav import UAVParams
from .wp2_theory import RobustSampledDataBounds

if TYPE_CHECKING:
    from .multi_uav import MultiUAVScenario


Array = NDArray[np.float64]


@dataclass(frozen=True)
class AxisHoverInvariantCertificate:
    axis: int
    closed_loop_matrix: Array
    disturbance_matrix: Array
    lyapunov_matrix: Array
    ellipsoid_radius: float
    contraction_factor: float
    disturbance_radius: float
    discretization_radius: float
    discretization_slew_bound: float
    position_radius: float
    velocity_radius: float
    interval_velocity_radius: float
    action_deviation_bound: float
    slew_bound: float
    interval_position_radius: float
    invariant: bool


@dataclass(frozen=True)
class AgentHoverInvariantCertificate:
    axes: tuple[AxisHoverInvariantCertificate, ...]
    equilibrium_action: Array
    interval_position_norm_radius: float
    action_limits_satisfied: bool
    slew_limits_satisfied: bool
    velocity_limits_satisfied: bool

    @property
    def invariant(self) -> bool:
        return bool(
            all(item.invariant for item in self.axes)
            and self.action_limits_satisfied
            and self.slew_limits_satisfied
            and self.velocity_limits_satisfied
        )


@dataclass(frozen=True)
class MultiUAVHoverTerminalCertificate:
    anchors: Array
    agents: tuple[AgentHoverInvariantCertificate, ...]
    pairwise_clearance: Array
    obstacle_clearance: Array
    admitted: bool
    reasons: tuple[str, ...]
    position_gain: float
    velocity_gain: float


def _rk4_axis_coefficients(drag: float, period: float) -> tuple[Array, Array]:
    """Return RK4 A and unit-acceleration B for one drag axis."""

    h = (
        period
        - 0.5 * drag * period**2
        + (drag**2) * period**3 / 6.0
        - (drag**3) * period**4 / 24.0
    )
    position_acceleration = (
        0.5 * period**2
        - drag * period**3 / 6.0
        + (drag**2) * period**4 / 24.0
    )
    velocity_multiplier = (
        1.0
        - drag * period
        + 0.5 * (drag**2) * period**2
        - (drag**3) * period**3 / 6.0
        + (drag**4) * period**4 / 24.0
    )
    return (
        np.array([[1.0, h], [0.0, velocity_multiplier]], dtype=float),
        np.array([position_acceleration, h], dtype=float),
    )


def _exact_axis_coefficients(drag: float, period: float) -> tuple[Array, Array]:
    """Return the exact zero-order-hold flow for one linear drag axis."""

    if abs(drag) < 1e-14:
        h = period
        position_acceleration = 0.5 * period**2
        velocity_multiplier = 1.0
    else:
        velocity_multiplier = float(np.exp(-drag * period))
        h = float(-np.expm1(-drag * period) / drag)
        position_acceleration = float((period - h) / drag)
    return (
        np.array([[1.0, h], [0.0, velocity_multiplier]], dtype=float),
        np.array([position_acceleration, h], dtype=float),
    )


def _rk4_exact_error_corners(
    params: UAVParams,
    bounds: RobustSampledDataBounds,
    axis: int,
) -> Array:
    """Bound exact-flow minus RK4 error over the certified input domain."""

    drag = float(params.actual_drag[axis])
    rk4_plant, rk4_input = _rk4_axis_coefficients(drag, bounds.sample_period)
    exact_plant, exact_input = _exact_axis_coefficients(
        drag, bounds.sample_period
    )
    velocity_bound = bounds.velocity_norm_bound / np.sqrt(3.0)
    constant_acceleration_bound = (
        params.control_effectiveness[axis] * params.acceleration_limit[axis]
        + abs(params.wind_acceleration[axis])
    )
    errors = []
    for velocity_sign, acceleration_sign in product((-1.0, 1.0), repeat=2):
        state = np.array([0.0, velocity_sign * velocity_bound])
        constant_acceleration = acceleration_sign * constant_acceleration_bound
        errors.append(
            (exact_plant - rk4_plant) @ state
            + (exact_input - rk4_input) * constant_acceleration
        )
    return np.asarray(errors)


def _axis_certificate(
    params: UAVParams,
    bounds: RobustSampledDataBounds,
    axis: int,
    position_gain: float,
    velocity_gain: float,
) -> AxisHoverInvariantCertificate:
    plant, unit_acceleration = _rk4_axis_coefficients(
        float(params.actual_drag[axis]), bounds.sample_period
    )
    feedback = np.array([-position_gain, -velocity_gain], dtype=float)
    control_column = (
        unit_acceleration[:, None] * params.control_effectiveness[axis]
    )
    closed_loop = plant + control_column @ feedback[None, :]
    _, exact_unit_acceleration = _exact_axis_coefficients(
        float(params.actual_drag[axis]), bounds.sample_period
    )
    process_columns = np.diag(exact_unit_acceleration)
    disturbance_matrix = np.column_stack(
        [process_columns, control_column @ feedback[None, :]]
    )
    lyapunov = solve_discrete_lyapunov(closed_loop.T, np.eye(2))
    generalized = eigvalsh(
        closed_loop.T @ lyapunov @ closed_loop, lyapunov
    )
    contraction = float(np.sqrt(np.max(generalized)))
    corners = product((-1.0, 1.0), repeat=4)
    radii = np.array(
        [
            bounds.process_acceleration_inf,
            bounds.process_acceleration_inf,
            bounds.position_error_inf,
            bounds.velocity_error_inf,
        ]
    )
    modeled_disturbance_radius = max(
        float(
            np.sqrt(
                (disturbance_matrix @ (np.asarray(signs) * radii))
                @ lyapunov
                @ (disturbance_matrix @ (np.asarray(signs) * radii))
            )
        )
        for signs in corners
    )
    discretization_errors = _rk4_exact_error_corners(
        params, bounds, axis
    )
    discretization_radius = max(
        float(np.sqrt(error @ lyapunov @ error))
        for error in discretization_errors
    )
    disturbance_radius = modeled_disturbance_radius + discretization_radius
    invariant = bool(contraction < 1.0 - 1e-12)
    ellipsoid_radius = (
        disturbance_radius / (1.0 - contraction)
        if invariant
        else np.inf
    )
    inverse_lyapunov = np.linalg.inv(lyapunov)

    def support(direction: Array) -> float:
        return float(
            ellipsoid_radius
            * np.sqrt(direction @ inverse_lyapunov @ direction)
        )

    position_radius = support(np.array([1.0, 0.0]))
    velocity_radius = support(np.array([0.0, 1.0]))
    state_action_deviation = support(feedback)
    measurement_action_deviation = (
        position_gain * bounds.position_error_inf
        + velocity_gain * bounds.velocity_error_inf
    )
    action_deviation = state_action_deviation + measurement_action_deviation

    # Once the terminal controller is active, the previous command was the
    # same measured feedback at the preceding sample.  Bound its one-step
    # change from the invariant state, plant/process change, and independent
    # current/next measurement errors.
    state_slew_direction = feedback @ (closed_loop - np.eye(2))
    state_slew = support(state_slew_direction)
    process_slew = bounds.process_acceleration_inf * (
        abs(float(feedback[0] * exact_unit_acceleration[0]))
        + abs(float(feedback[1] * exact_unit_acceleration[1]))
    )
    feedback_measurement_dynamics = feedback @ control_column @ feedback[None, :]
    measurement_dynamics_slew = (
        abs(float(feedback_measurement_dynamics[0]))
        * bounds.position_error_inf
        + abs(float(feedback_measurement_dynamics[1]))
        * bounds.velocity_error_inf
    )
    measurement_change_slew = 2.0 * measurement_action_deviation
    discretization_slew = max(
        abs(float(feedback @ error)) for error in discretization_errors
    )
    slew_bound = float(
        state_slew
        + process_slew
        + measurement_dynamics_slew
        + measurement_change_slew
        + discretization_slew
    )

    acceleration_bound = (
        params.control_effectiveness[axis] * action_deviation
        + params.actual_drag[axis] * velocity_radius
        + bounds.process_acceleration_inf
    )
    interval_position_radius = float(
        position_radius
        + bounds.sample_period * velocity_radius
        + 0.5 * bounds.sample_period**2 * acceleration_bound
    )
    interval_velocity_radius = float(
        velocity_radius + bounds.sample_period * acceleration_bound
    )
    return AxisHoverInvariantCertificate(
        axis=axis,
        closed_loop_matrix=closed_loop,
        disturbance_matrix=disturbance_matrix,
        lyapunov_matrix=lyapunov,
        ellipsoid_radius=float(ellipsoid_radius),
        contraction_factor=contraction,
        disturbance_radius=float(disturbance_radius),
        discretization_radius=float(discretization_radius),
        discretization_slew_bound=float(discretization_slew),
        position_radius=position_radius,
        velocity_radius=velocity_radius,
        interval_velocity_radius=interval_velocity_radius,
        action_deviation_bound=float(action_deviation),
        slew_bound=slew_bound,
        interval_position_radius=interval_position_radius,
        invariant=invariant,
    )


def certify_agent_hover_invariant(
    params: UAVParams,
    bounds: RobustSampledDataBounds,
    *,
    position_gain: float = 2.0,
    velocity_gain: float = 2.0,
) -> AgentHoverInvariantCertificate:
    """Certify one agent's hover tube independently of task geometry."""

    if position_gain <= 0.0 or velocity_gain <= 0.0:
        raise ValueError("terminal feedback gains must be positive")
    axes = tuple(
        _axis_certificate(params, bounds, axis, position_gain, velocity_gain)
        for axis in range(3)
    )
    equilibrium = -params.wind_acceleration / params.control_effectiveness
    action_ok = bool(
        np.all(
            np.abs(equilibrium)
            + np.asarray([axis.action_deviation_bound for axis in axes])
            <= params.acceleration_limit + 1e-12
        )
    )
    slew_ok = bool(
        np.all(
            np.asarray([axis.slew_bound for axis in axes])
            <= params.acceleration_rate_limit * bounds.sample_period + 1e-12
        )
    )
    component_limit = bounds.velocity_norm_bound / np.sqrt(3.0)
    velocity_ok = bool(
        np.all(
            np.asarray([axis.interval_velocity_radius for axis in axes])
            <= component_limit + 1e-12
        )
    )
    radius = float(
        np.linalg.norm([axis.interval_position_radius for axis in axes])
    )
    return AgentHoverInvariantCertificate(
        axes=axes,
        equilibrium_action=equilibrium,
        interval_position_norm_radius=radius,
        action_limits_satisfied=action_ok,
        slew_limits_satisfied=slew_ok,
        velocity_limits_satisfied=velocity_ok,
    )


def terminal_anchor_separation_requirement(
    first: AgentHoverInvariantCertificate,
    second: AgentHoverInvariantCertificate,
    minimum_separation: float,
    *,
    construction_slack: float = 0.0,
) -> float:
    """Return the center distance required by two certified terminal tubes."""

    if not np.isfinite(minimum_separation) or minimum_separation <= 0.0:
        raise ValueError("minimum separation must be finite and positive")
    if not np.isfinite(construction_slack) or construction_slack < 0.0:
        raise ValueError("construction slack must be finite and non-negative")
    if not first.invariant or not second.invariant:
        raise ValueError("terminal spacing requires invariant agent certificates")
    return float(
        minimum_separation
        + first.interval_position_norm_radius
        + second.interval_position_norm_radius
        + construction_slack
    )


def certify_hover_terminal_set(
    scenario: MultiUAVScenario,
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
    *,
    anchors: Array | None = None,
    position_gain: float = 2.0,
    velocity_gain: float = 2.0,
) -> MultiUAVHoverTerminalCertificate:
    """Certify a robust multi-UAV hover terminal set around fixed anchors."""

    if len(params) != scenario.agent_count:
        raise ValueError("one parameter set is required per agent")
    if position_gain <= 0.0 or velocity_gain <= 0.0:
        raise ValueError("terminal feedback gains must be positive")
    anchor_array = (
        scenario.goal_positions.copy()
        if anchors is None
        else np.asarray(anchors, dtype=float).copy()
    )
    if anchor_array.shape != (scenario.agent_count, 3) or not np.all(
        np.isfinite(anchor_array)
    ):
        raise ValueError("terminal anchors must be finite with shape (N,3)")

    agent_certificates: list[AgentHoverInvariantCertificate] = []
    reasons: list[str] = []
    for index, item in enumerate(params):
        certificate = certify_agent_hover_invariant(
            item,
            bounds,
            position_gain=position_gain,
            velocity_gain=velocity_gain,
        )
        agent_certificates.append(certificate)
        if not certificate.invariant:
            reasons.append(f"agent {index} terminal dynamics or actuator bounds fail")

    pair_clearance: list[float] = []
    for first in range(scenario.agent_count):
        for second in range(first + 1, scenario.agent_count):
            clearance = float(
                np.linalg.norm(anchor_array[first] - anchor_array[second])
                - agent_certificates[first].interval_position_norm_radius
                - agent_certificates[second].interval_position_norm_radius
                - scenario.minimum_separation
            )
            pair_clearance.append(clearance)
            if clearance < -1e-12:
                reasons.append(
                    f"terminal tubes for agents {first} and {second} overlap"
                )

    obstacle_clearance: list[float] = []
    for agent in range(scenario.agent_count):
        for obstacle in scenario.obstacles:
            clearance = float(
                np.linalg.norm(anchor_array[agent] - obstacle.center)
                - agent_certificates[agent].interval_position_norm_radius
                - obstacle.effective_radius
            )
            obstacle_clearance.append(clearance)
            if clearance < -1e-12:
                reasons.append(f"agent {agent} terminal tube overlaps an obstacle")

    return MultiUAVHoverTerminalCertificate(
        anchors=anchor_array,
        agents=tuple(agent_certificates),
        pairwise_clearance=np.asarray(pair_clearance, dtype=float),
        obstacle_clearance=np.asarray(obstacle_clearance, dtype=float),
        admitted=not reasons,
        reasons=tuple(reasons),
        position_gain=float(position_gain),
        velocity_gain=float(velocity_gain),
    )


def hover_terminal_backup_action(
    measured_states: Array,
    certificate: MultiUAVHoverTerminalCertificate,
    params: Sequence[UAVParams],
) -> Array:
    """Evaluate the certified measured-state hover controller."""

    states = np.asarray(measured_states, dtype=float)
    if states.shape != (len(params), 6):
        raise ValueError("measured states must have shape (N,6)")
    if len(params) != len(certificate.agents):
        raise ValueError("parameter and certificate agent counts disagree")
    position_error = states[:, :3] - certificate.anchors
    velocity = states[:, 3:]
    equilibrium = np.vstack(
        [item.equilibrium_action for item in certificate.agents]
    )
    return (
        equilibrium
        - certificate.position_gain * position_error
        - certificate.velocity_gain * velocity
    )


def hover_terminal_membership(
    true_states: Array,
    previous_actions: Array,
    measured_states: Array,
    certificate: MultiUAVHoverTerminalCertificate,
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
) -> bool:
    """Check terminal ellipsoids and the first backup-command slew transition."""

    states = np.asarray(true_states, dtype=float)
    previous = np.asarray(previous_actions, dtype=float)
    measured = np.asarray(measured_states, dtype=float)
    if states.shape != (len(params), 6) or previous.shape != (len(params), 3):
        raise ValueError("terminal state/action arrays have invalid shapes")
    action = hover_terminal_backup_action(measured, certificate, params)
    for agent, agent_certificate in enumerate(certificate.agents):
        for axis, axis_certificate in enumerate(agent_certificate.axes):
            value = np.array(
                [
                    states[agent, axis] - certificate.anchors[agent, axis],
                    states[agent, 3 + axis],
                ]
            )
            if (
                value @ axis_certificate.lyapunov_matrix @ value
                > axis_certificate.ellipsoid_radius**2 + 1e-10
            ):
                return False
        delta = params[agent].acceleration_rate_limit * bounds.sample_period
        if np.any(np.abs(action[agent] - previous[agent]) > delta + 1e-10):
            return False
    return bool(certificate.admitted)


def hover_terminal_measured_membership(
    measured_states: Array,
    previous_actions: Array,
    certificate: MultiUAVHoverTerminalCertificate,
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
) -> bool:
    """Causally certify true terminal membership from bounded measurements."""

    measured = np.asarray(measured_states, dtype=float)
    previous = np.asarray(previous_actions, dtype=float)
    if measured.shape != (len(params), 6) or previous.shape != (len(params), 3):
        raise ValueError("terminal measured state/action arrays have invalid shapes")
    if not certificate.admitted:
        return False
    action = hover_terminal_backup_action(measured, certificate, params)
    error_corners = np.asarray(
        list(product((-1.0, 1.0), repeat=2)), dtype=float
    ) * np.array([bounds.position_error_inf, bounds.velocity_error_inf])
    for agent, agent_certificate in enumerate(certificate.agents):
        for axis, axis_certificate in enumerate(agent_certificate.axes):
            center = np.array(
                [
                    measured[agent, axis] - certificate.anchors[agent, axis],
                    measured[agent, 3 + axis],
                ]
            )
            center_radius = float(
                np.sqrt(
                    center
                    @ axis_certificate.lyapunov_matrix
                    @ center
                )
            )
            error_radius = max(
                float(
                    np.sqrt(
                        error
                        @ axis_certificate.lyapunov_matrix
                        @ error
                    )
                )
                for error in error_corners
            )
            if (
                center_radius + error_radius
                > axis_certificate.ellipsoid_radius + 1e-12
            ):
                return False
        delta = params[agent].acceleration_rate_limit * bounds.sample_period
        if np.any(np.abs(action[agent] - previous[agent]) > delta + 1e-12):
            return False
    return True
