"""Finite-horizon affine backup plans ending in the invariant hover set."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import product
from threading import RLock
from time import perf_counter
from typing import TYPE_CHECKING, Generator, Sequence

import numpy as np
from numpy.typing import NDArray

from .single_uav import UAVParams, rk4_step
from .wp2_terminal import (
    AgentHoverInvariantCertificate,
    MultiUAVHoverTerminalCertificate,
    _axis_certificate,
    _rk4_axis_coefficients,
    hover_terminal_backup_action,
)
from .wp2_theory import RobustSampledDataBounds

if TYPE_CHECKING:
    from .multi_uav import MultiUAVScenario


Array = NDArray[np.float64]
_AGENT_CERTIFICATE_CACHE: dict[tuple[float, ...], tuple[AgentHoverInvariantCertificate, ...]] = {}
_AGENT_CERTIFICATE_CACHE_LOCK = RLock()
_PLANNER_STATIC_CACHE: dict[
    tuple[float, ...],
    tuple[tuple[AgentHoverInvariantCertificate, ...], Array, Array, Array, Array],
] = {}


@dataclass(frozen=True)
class FiniteHorizonBackupPlan:
    """Shiftable affine-feedback plan with a certified terminal tube."""

    center_states: Array
    nominal_actions: Array
    tube_p_radii: Array
    anchors: Array
    terminal_certificate: MultiUAVHoverTerminalCertificate | None
    valid: bool
    reason: str
    minimum_pair_clearance: float
    minimum_obstacle_clearance: float
    minimum_velocity_clearance: float
    minimum_action_clearance: float
    minimum_slew_clearance: float
    position_gain: float
    velocity_gain: float
    mission_prefix_steps: int = 0

    @property
    def horizon_steps(self) -> int:
        return int(self.nominal_actions.shape[0])

    def action(self, step: int, measured_states: Array) -> Array:
        if not self.valid:
            raise ValueError("cannot execute an invalid backup plan")
        if not 0 <= step < self.horizon_steps:
            raise IndexError("backup-plan step is outside the horizon")
        measured = np.asarray(measured_states, dtype=float)
        center = self.center_states[step]
        if measured.shape != center.shape:
            raise ValueError("measured state shape does not match the plan")
        error = measured - center
        return (
            self.nominal_actions[step]
            - self.position_gain * error[:, :3]
            - self.velocity_gain * error[:, 3:]
        )

    def measured_tube_consistency(
        self,
        step: int,
        measured_states: Array,
        bounds: RobustSampledDataBounds,
    ) -> bool:
        """Check that a measurement is consistent with the certified tube."""

        if not self.valid or self.terminal_certificate is None:
            return False
        if not 0 <= step <= self.horizon_steps:
            return False
        measured = np.asarray(measured_states, dtype=float)
        center = self.center_states[step]
        if measured.shape != center.shape:
            raise ValueError("measured state shape does not match the plan")
        error_corners = np.asarray(
            list(product((-1.0, 1.0), repeat=2)), dtype=float
        ) * np.array([bounds.position_error_inf, bounds.velocity_error_inf])
        for agent, agent_certificate in enumerate(
            self.terminal_certificate.agents
        ):
            for axis, axis_certificate in enumerate(agent_certificate.axes):
                measured_error = np.array(
                    [
                        measured[agent, axis] - center[agent, axis],
                        measured[agent, 3 + axis] - center[agent, 3 + axis],
                    ]
                )
                measured_radius = float(
                    np.sqrt(
                        measured_error
                        @ axis_certificate.lyapunov_matrix
                        @ measured_error
                    )
                )
                uncertainty_radius = max(
                    float(
                        np.sqrt(
                            corner
                            @ axis_certificate.lyapunov_matrix
                            @ corner
                        )
                    )
                    for corner in error_corners
                )
                # The shifted plan already proves tube membership inductively
                # under the declared disturbances.  This runtime monitor asks
                # only whether the new measurement could have come from that
                # tube; demanding containment of its whole error box would
                # create false rejections of valid executions.
                if (
                    measured_radius - uncertainty_radius
                    > self.tube_p_radii[step, agent, axis] + 1e-10
                ):
                    return False
        return True


@dataclass(frozen=True)
class CertifiedBackupHandoff:
    """A replacement plan tied to one exact suffix step of a source plan."""

    source_plan: FiniteHorizonBackupPlan
    handoff_step: int
    replacement_plan: FiniteHorizonBackupPlan

    @property
    def valid(self) -> bool:
        if not self.source_plan.valid or not self.replacement_plan.valid:
            return False
        if not 0 <= self.handoff_step < self.source_plan.horizon_steps:
            return False
        replacement = self.replacement_plan
        source = self.source_plan
        return bool(
            np.allclose(
                replacement.center_states[0],
                source.center_states[self.handoff_step],
                rtol=0.0,
                atol=1e-12,
            )
            and np.allclose(
                replacement.tube_p_radii[0],
                source.tube_p_radii[self.handoff_step],
                rtol=0.0,
                atol=1e-12,
            )
            and np.allclose(
                replacement.nominal_actions[0],
                source.nominal_actions[self.handoff_step],
                rtol=0.0,
                atol=1e-12,
            )
            and replacement.position_gain == source.position_gain
            and replacement.velocity_gain == source.velocity_gain
        )


@dataclass(frozen=True)
class MeasurementConditionedTubeReset:
    """A measurement-centered replacement tied to one current source step."""

    source_plan: FiniteHorizonBackupPlan
    source_step: int
    measured_states: Array
    previous_actions: Array
    source_command: Array
    measurement_initial_p_radii: Array
    source_measurement_consistent: bool
    replacement_plan: FiniteHorizonBackupPlan
    measurement_centered: bool = True

    @property
    def valid(self) -> bool:
        source = self.source_plan
        replacement = self.replacement_plan
        if (
            not source.valid
            or not replacement.valid
            or not self.source_measurement_consistent
            or not 0 <= self.source_step < source.horizon_steps
        ):
            return False
        measured = np.asarray(self.measured_states, dtype=float)
        previous = np.asarray(self.previous_actions, dtype=float)
        command = np.asarray(self.source_command, dtype=float)
        count = source.center_states.shape[1]
        if (
            measured.shape != (count, 6)
            or previous.shape != (count, 3)
            or command.shape != (count, 3)
        ):
            return False
        return bool(
            np.all(np.isfinite(measured))
            and np.all(np.isfinite(previous))
            and np.all(np.isfinite(command))
            and np.allclose(
                replacement.center_states[0],
                measured
                if self.measurement_centered
                else source.center_states[self.source_step],
                rtol=0.0,
                atol=1e-12,
            )
            and np.allclose(
                replacement.tube_p_radii[0],
                self.measurement_initial_p_radii,
                rtol=0.0,
                atol=1e-12,
            )
            and np.allclose(
                source.action(self.source_step, measured),
                command,
                rtol=0.0,
                atol=1e-12,
            )
            and np.allclose(
                replacement.action(0, measured),
                command,
                rtol=0.0,
                atol=1e-12,
            )
            and replacement.position_gain == source.position_gain
            and replacement.velocity_gain == source.velocity_gain
            and replacement.minimum_slew_clearance >= -1e-10
        )


@dataclass
class FiniteHorizonBackupExecutor:
    """Execute a certified plan by shifting it, then hold its terminal set."""

    plan: FiniteHorizonBackupPlan
    params: Sequence[UAVParams]
    bounds: RobustSampledDataBounds
    step_index: int = 0

    def __post_init__(self) -> None:
        if not self.plan.valid or self.plan.terminal_certificate is None:
            raise ValueError("the executor requires a valid terminal backup plan")
        if len(self.params) != self.plan.center_states.shape[1]:
            raise ValueError("parameter and plan agent counts disagree")
        if not 0 <= self.step_index <= self.plan.horizon_steps:
            raise ValueError("initial backup step is outside the plan")
        self.params = tuple(self.params)

    @property
    def phase(self) -> str:
        return (
            "transit"
            if self.step_index < self.plan.horizon_steps
            else "terminal"
        )

    @property
    def remaining_transit_steps(self) -> int:
        return max(0, self.plan.horizon_steps - self.step_index)

    def command(
        self, measured_states: Array, previous_actions: Array
    ) -> Array:
        """Return the certified command for the current, unshifted step."""

        if self.phase == "transit":
            if not self.plan.measured_tube_consistency(
                self.step_index, measured_states, self.bounds
            ):
                raise RuntimeError(
                    "measured state is outside the certified backup tube"
                )
            return self.plan.action(self.step_index, measured_states)
        certificate = self.plan.terminal_certificate
        assert certificate is not None
        measured = np.asarray(measured_states, dtype=float)
        error_corners = np.asarray(
            list(product((-1.0, 1.0), repeat=2)), dtype=float
        ) * np.array(
            [self.bounds.position_error_inf, self.bounds.velocity_error_inf]
        )
        for agent, agent_certificate in enumerate(certificate.agents):
            for axis, axis_certificate in enumerate(agent_certificate.axes):
                center = np.array(
                    [
                        measured[agent, axis] - certificate.anchors[agent, axis],
                        measured[agent, 3 + axis],
                    ]
                )
                measured_radius = float(
                    np.sqrt(
                        center
                        @ axis_certificate.lyapunov_matrix
                        @ center
                    )
                )
                uncertainty_radius = max(
                    float(
                        np.sqrt(
                            corner
                            @ axis_certificate.lyapunov_matrix
                            @ corner
                        )
                    )
                    for corner in error_corners
                )
                if (
                    measured_radius - uncertainty_radius
                    > axis_certificate.ellipsoid_radius + 1e-10
                ):
                    raise RuntimeError(
                        "measurement is inconsistent with the invariant terminal set"
                    )
        return hover_terminal_backup_action(
            measured_states, certificate, self.params
        )

    def shift(self) -> None:
        """Commit one applied transit action and retain the safe suffix."""

        if self.step_index < self.plan.horizon_steps:
            self.step_index += 1

    def try_install_handoff(self, handoff: CertifiedBackupHandoff) -> bool:
        """Atomically install an on-time, exactly aligned replacement plan."""

        if (
            handoff.source_plan is not self.plan
            or handoff.handoff_step != self.step_index
            or not handoff.valid
        ):
            return False
        self.plan = handoff.replacement_plan
        self.step_index = 0
        return True

    def try_install_measurement_reset(
        self,
        reset: MeasurementConditionedTubeReset,
        measured_states: Array,
        previous_actions: Array,
    ) -> bool:
        """Atomically install an exact current-sample tube reset."""

        measured = np.asarray(measured_states, dtype=float)
        previous = np.asarray(previous_actions, dtype=float)
        if (
            reset.source_plan is not self.plan
            or reset.source_step != self.step_index
            or not reset.valid
            or not np.allclose(
                measured, reset.measured_states, rtol=0.0, atol=1e-12
            )
            or not np.allclose(
                previous, reset.previous_actions, rtol=0.0, atol=1e-12
            )
        ):
            return False
        self.plan = reset.replacement_plan
        self.step_index = 0
        return True


def _agent_certificates(
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
    position_gain: float,
    velocity_gain: float,
) -> tuple[AgentHoverInvariantCertificate, ...]:
    key_values: list[float] = [
        bounds.position_error_inf,
        bounds.velocity_error_inf,
        bounds.process_acceleration_inf,
        bounds.sample_period,
        bounds.velocity_norm_bound,
        position_gain,
        velocity_gain,
    ]
    for item in params:
        for values in (
            item.nominal_drag,
            item.actual_drag,
            item.control_effectiveness,
            item.wind_acceleration,
            item.acceleration_limit,
            item.acceleration_rate_limit,
        ):
            key_values.extend(float(value) for value in values)
        key_values.append(float(item.speed_limit))
    key = tuple(key_values)
    with _AGENT_CERTIFICATE_CACHE_LOCK:
        cached = _AGENT_CERTIFICATE_CACHE.get(key)
    if cached is not None:
        return cached
    agents: list[AgentHoverInvariantCertificate] = []
    for item in params:
        axes = tuple(
            _axis_certificate(
                item, bounds, axis, position_gain, velocity_gain
            )
            for axis in range(3)
        )
        equilibrium = -item.wind_acceleration / item.control_effectiveness
        action_ok = bool(
            np.all(
                np.abs(equilibrium)
                + np.asarray(
                    [axis.action_deviation_bound for axis in axes]
                )
                <= item.acceleration_limit + 1e-12
            )
        )
        slew_ok = bool(
            np.all(
                np.asarray([axis.slew_bound for axis in axes])
                <= item.acceleration_rate_limit * bounds.sample_period + 1e-12
            )
        )
        velocity_ok = bool(
            np.all(
                np.asarray([axis.velocity_radius for axis in axes])
                <= bounds.velocity_norm_bound / np.sqrt(3.0) + 1e-12
            )
        )
        agents.append(
            AgentHoverInvariantCertificate(
                axes=axes,
                equilibrium_action=equilibrium,
                interval_position_norm_radius=float(
                    np.linalg.norm(
                        [axis.interval_position_radius for axis in axes]
                    )
                ),
                action_limits_satisfied=action_ok,
                slew_limits_satisfied=slew_ok,
                velocity_limits_satisfied=velocity_ok,
            )
        )
    result = tuple(agents)
    with _AGENT_CERTIFICATE_CACHE_LOCK:
        if len(_AGENT_CERTIFICATE_CACHE) >= 128:
            _AGENT_CERTIFICATE_CACHE.pop(next(iter(_AGENT_CERTIFICATE_CACHE)))
        _AGENT_CERTIFICATE_CACHE[key] = result
    return result


def _assemble_terminal_certificate(
    scenario: MultiUAVScenario,
    agents: tuple[AgentHoverInvariantCertificate, ...],
    anchors: Array,
    position_gain: float,
    velocity_gain: float,
) -> MultiUAVHoverTerminalCertificate:
    reasons = [
        f"agent {index} terminal dynamics or actuator bounds fail"
        for index, item in enumerate(agents)
        if not item.invariant
    ]
    pair_clearance: list[float] = []
    for first in range(scenario.agent_count):
        for second in range(first + 1, scenario.agent_count):
            clearance = float(
                np.linalg.norm(anchors[first] - anchors[second])
                - agents[first].interval_position_norm_radius
                - agents[second].interval_position_norm_radius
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
                np.linalg.norm(anchors[agent] - obstacle.center)
                - agents[agent].interval_position_norm_radius
                - obstacle.effective_radius
            )
            obstacle_clearance.append(clearance)
            if clearance < -1e-12:
                reasons.append(f"agent {agent} terminal tube overlaps an obstacle")
    return MultiUAVHoverTerminalCertificate(
        anchors=anchors.copy(),
        agents=agents,
        pairwise_clearance=np.asarray(pair_clearance, dtype=float),
        obstacle_clearance=np.asarray(obstacle_clearance, dtype=float),
        admitted=not reasons,
        reasons=tuple(reasons),
        position_gain=position_gain,
        velocity_gain=velocity_gain,
    )


def _initial_p_radii(
    agents: Sequence[AgentHoverInvariantCertificate],
    bounds: RobustSampledDataBounds,
) -> Array:
    corners = np.asarray(
        list(product((-1.0, 1.0), repeat=2)), dtype=float
    ) * np.array([bounds.position_error_inf, bounds.velocity_error_inf])
    values = np.zeros((len(agents), 3))
    for agent, certificate in enumerate(agents):
        for axis, item in enumerate(certificate.axes):
            values[agent, axis] = max(
                float(np.sqrt(error @ item.lyapunov_matrix @ error))
                for error in corners
            )
    return values


def _planner_static_data(
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
    position_gain: float,
    velocity_gain: float,
) -> tuple[tuple[AgentHoverInvariantCertificate, ...], Array, Array, Array, Array]:
    key_values: list[float] = [
        bounds.position_error_inf,
        bounds.velocity_error_inf,
        bounds.process_acceleration_inf,
        bounds.sample_period,
        bounds.velocity_norm_bound,
        position_gain,
        velocity_gain,
    ]
    for item in params:
        for values in (
            item.nominal_drag,
            item.actual_drag,
            item.control_effectiveness,
            item.wind_acceleration,
            item.acceleration_limit,
            item.acceleration_rate_limit,
        ):
            key_values.extend(float(value) for value in values)
        key_values.append(float(item.speed_limit))
    key = tuple(key_values)
    with _AGENT_CERTIFICATE_CACHE_LOCK:
        cached = _PLANNER_STATIC_CACHE.get(key)
    if cached is not None:
        return cached
    agents = _agent_certificates(params, bounds, position_gain, velocity_gain)
    action_coefficients = np.zeros((len(params), 3))
    position_coefficients = np.zeros((len(params), 3))
    velocity_coefficients = np.zeros((len(params), 3))
    feedback_direction = np.array([-position_gain, -velocity_gain])
    position_direction = np.array([1.0, 0.0])
    velocity_direction = np.array([0.0, 1.0])
    for agent, agent_certificate in enumerate(agents):
        for axis, axis_certificate in enumerate(agent_certificate.axes):
            inverse = np.linalg.inv(axis_certificate.lyapunov_matrix)
            action_coefficients[agent, axis] = float(
                np.sqrt(feedback_direction @ inverse @ feedback_direction)
            )
            position_coefficients[agent, axis] = float(
                np.sqrt(position_direction @ inverse @ position_direction)
            )
            velocity_coefficients[agent, axis] = float(
                np.sqrt(velocity_direction @ inverse @ velocity_direction)
            )
    result = (
        agents,
        action_coefficients,
        position_coefficients,
        velocity_coefficients,
        _initial_p_radii(agents, bounds),
    )
    with _AGENT_CERTIFICATE_CACHE_LOCK:
        if len(_PLANNER_STATIC_CACHE) >= 128:
            _PLANNER_STATIC_CACHE.pop(next(iter(_PLANNER_STATIC_CACHE)))
        _PLANNER_STATIC_CACHE[key] = result
    return result


def _support(item, radius: float, direction: Array) -> float:
    inverse = np.linalg.inv(item.lyapunov_matrix)
    return float(radius * np.sqrt(direction @ inverse @ direction))


def _invalid_plan(
    states: Array,
    actions: list[Array],
    radii: list[Array],
    reason: str,
    clearances: tuple[float, float, float, float, float],
    position_gain: float,
    velocity_gain: float,
) -> FiniteHorizonBackupPlan:
    count = states.shape[1]
    return FiniteHorizonBackupPlan(
        center_states=states,
        nominal_actions=(
            np.asarray(actions, dtype=float)
            if actions
            else np.zeros((0, count, 3))
        ),
        tube_p_radii=np.asarray(radii, dtype=float),
        anchors=states[-1, :, :3].copy(),
        terminal_certificate=None,
        valid=False,
        reason=reason,
        minimum_pair_clearance=clearances[0],
        minimum_obstacle_clearance=clearances[1],
        minimum_velocity_clearance=clearances[2],
        minimum_action_clearance=clearances[3],
        minimum_slew_clearance=clearances[4],
        position_gain=position_gain,
        velocity_gain=velocity_gain,
    )


def build_finite_horizon_backup_plan(
    measured_states: Array,
    previous_actions: Array,
    scenario: MultiUAVScenario,
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
    *,
    maximum_steps: int = 300,
    minimum_steps: int = 2,
    position_gain: float = 2.0,
    velocity_gain: float = 2.0,
    braking_gain: float = 2.0,
    initial_tube_p_radii: Array | None = None,
    fixed_first_nominal_actions: Array | None = None,
    certified_first_slew_clearance: float | None = None,
) -> FiniteHorizonBackupPlan:
    """Build and certify a robust stopping plan to a local hover terminal set.

    The nominal trajectory brakes each UAV independently.  Around it, the
    stored policy applies the same measured-state feedback used by the terminal
    controller.  A scalar Lyapunov radius is propagated per agent and axis.
    The plan is accepted only when every interval is safe and its final tube is
    contained in an admissible invariant hover set.
    """

    center = np.asarray(measured_states, dtype=float).copy()
    previous = np.asarray(previous_actions, dtype=float).copy()
    count = scenario.agent_count
    if center.shape != (count, 6) or previous.shape != (count, 3):
        raise ValueError("backup initial arrays must have shapes (N,6) and (N,3)")
    if len(params) != count:
        raise ValueError("one parameter set is required per agent")
    if maximum_steps < minimum_steps or minimum_steps < 1:
        raise ValueError("backup horizon bounds are invalid")
    (
        agents,
        action_support_coefficients,
        position_support_coefficients,
        velocity_support_coefficients,
        measurement_initial_radii,
    ) = _planner_static_data(
        params, bounds, position_gain, velocity_gain
    )
    aligned_replacement = any(
        item is not None
        for item in (
            initial_tube_p_radii,
            fixed_first_nominal_actions,
            certified_first_slew_clearance,
        )
    )
    if aligned_replacement and any(
        item is None
        for item in (
            initial_tube_p_radii,
            fixed_first_nominal_actions,
            certified_first_slew_clearance,
        )
    ):
        raise ValueError(
            "aligned replacement requires initial radii, first actions, and slew clearance"
        )
    radius = (
        measurement_initial_radii.copy()
        if initial_tube_p_radii is None
        else np.asarray(initial_tube_p_radii, dtype=float).copy()
    )
    if radius.shape != (count, 3) or np.any(radius < 0.0) or not np.all(
        np.isfinite(radius)
    ):
        raise ValueError("initial tube radii must be finite, nonnegative, and shaped (N,3)")
    fixed_first = (
        None
        if fixed_first_nominal_actions is None
        else np.asarray(fixed_first_nominal_actions, dtype=float).copy()
    )
    if fixed_first is not None and (
        fixed_first.shape != (count, 3) or not np.all(np.isfinite(fixed_first))
    ):
        raise ValueError("fixed first actions must be finite and shaped (N,3)")
    if certified_first_slew_clearance is not None and (
        not np.isfinite(certified_first_slew_clearance)
        or certified_first_slew_clearance < -1e-10
    ):
        raise ValueError("the inherited first slew transition must be certified")
    centers = [center.copy()]
    radii = [radius.copy()]
    actions: list[Array] = []
    previous_nominal = previous.copy()
    component_limit = bounds.velocity_norm_bound / np.sqrt(3.0)
    min_pair = np.inf
    min_obstacle = np.inf
    min_velocity = np.inf
    min_action = np.inf
    min_slew = np.inf

    for step in range(maximum_steps):
        nominal = np.zeros((count, 3))
        for agent, item in enumerate(params):
            equilibrium = agents[agent].equilibrium_action
            desired = equilibrium - braking_gain * center[agent, 3:]
            for axis, axis_certificate in enumerate(agents[agent].axes):
                state_action = (
                    radius[agent, axis]
                    * action_support_coefficients[agent, axis]
                )
                measurement_action = (
                    position_gain * bounds.position_error_inf
                    + velocity_gain * bounds.velocity_error_inf
                )
                correction_bound = state_action + measurement_action
                action_limit = item.acceleration_limit[axis] - correction_bound
                if action_limit <= 0.0:
                    return _invalid_plan(
                        np.asarray(centers),
                        actions,
                        radii,
                        "affine feedback exhausts the acceleration limit",
                        (min_pair, min_obstacle, min_velocity, min_action, min_slew),
                        position_gain,
                        velocity_gain,
                    )
                if step == 0 and fixed_first is not None:
                    if abs(fixed_first[agent, axis]) > action_limit + 1e-10:
                        return _invalid_plan(
                            np.asarray(centers),
                            actions,
                            radii,
                            "aligned first action violates the acceleration limit",
                            (min_pair, min_obstacle, min_velocity, min_action, min_slew),
                            position_gain,
                            velocity_gain,
                        )
                    nominal[agent, axis] = fixed_first[agent, axis]
                else:
                    if step == 0:
                        lower = max(
                            -action_limit,
                            previous[agent, axis]
                            - item.acceleration_rate_limit[axis]
                            * bounds.sample_period,
                        )
                        upper = min(
                            action_limit,
                            previous[agent, axis]
                            + item.acceleration_rate_limit[axis]
                            * bounds.sample_period,
                        )
                    else:
                        nominal_rate = (
                            item.acceleration_rate_limit[axis]
                            * bounds.sample_period
                            - axis_certificate.slew_bound
                        )
                        if nominal_rate <= 0.0:
                            return _invalid_plan(
                                np.asarray(centers),
                                actions,
                                radii,
                                "feedback slew leaves no nominal slew authority",
                                (
                                    min_pair,
                                    min_obstacle,
                                    min_velocity,
                                    min_action,
                                    min_slew,
                                ),
                                position_gain,
                                velocity_gain,
                            )
                        lower = max(
                            -action_limit,
                            previous_nominal[agent, axis] - nominal_rate,
                        )
                        upper = min(
                            action_limit,
                            previous_nominal[agent, axis] + nominal_rate,
                        )
                    nominal[agent, axis] = float(
                        np.clip(desired[axis], lower, upper)
                    )
                min_action = min(
                    min_action,
                    action_limit - abs(nominal[agent, axis]),
                )
                if step == 0 and certified_first_slew_clearance is not None:
                    min_slew = min(min_slew, certified_first_slew_clearance)
                else:
                    applied_rate_bound = (
                        abs(nominal[agent, axis] - previous_nominal[agent, axis])
                        + (0.0 if step == 0 else axis_certificate.slew_bound)
                    )
                    min_slew = min(
                        min_slew,
                        item.acceleration_rate_limit[axis] * bounds.sample_period
                        - applied_rate_bound,
                    )

        interval_axis_radii = np.zeros((count, 3))
        for agent, item in enumerate(params):
            for axis in range(3):
                position_radius = (
                    radius[agent, axis]
                    * position_support_coefficients[agent, axis]
                )
                velocity_radius = (
                    radius[agent, axis]
                    * velocity_support_coefficients[agent, axis]
                )
                action_deviation = (
                    radius[agent, axis]
                    * action_support_coefficients[agent, axis]
                    + position_gain * bounds.position_error_inf
                    + velocity_gain * bounds.velocity_error_inf
                )
                acceleration_radius = (
                    item.control_effectiveness[axis] * action_deviation
                    + item.actual_drag[axis] * velocity_radius
                    + bounds.process_acceleration_inf
                )
                interval_axis_radii[agent, axis] = (
                    position_radius
                    + bounds.sample_period * velocity_radius
                    + 0.5 * bounds.sample_period**2 * acceleration_radius
                )
        interval_radii = np.linalg.norm(interval_axis_radii, axis=1)
        nominal_acceleration = np.vstack(
            [
                item.control_effectiveness * nominal[index]
                - item.actual_drag * center[index, 3:]
                + item.wind_acceleration
                for index, item in enumerate(params)
            ]
        )
        center_motion = np.linalg.norm(center[:, 3:], axis=1) * bounds.sample_period
        center_motion += 0.5 * bounds.sample_period**2 * np.linalg.norm(
            nominal_acceleration, axis=1
        )
        for first in range(count):
            for second in range(first + 1, count):
                clearance = float(
                    np.linalg.norm(center[first, :3] - center[second, :3])
                    - interval_radii[first]
                    - interval_radii[second]
                    - center_motion[first]
                    - center_motion[second]
                    - scenario.minimum_separation
                )
                min_pair = min(min_pair, clearance)
                if clearance < -1e-10:
                    return _invalid_plan(
                        np.asarray(centers), actions, radii,
                        "backup tube violates pairwise clearance",
                        (min_pair, min_obstacle, min_velocity, min_action, min_slew),
                        position_gain, velocity_gain,
                    )
        for agent in range(count):
            for obstacle in scenario.obstacles:
                clearance = float(
                    np.linalg.norm(center[agent, :3] - obstacle.center)
                    - interval_radii[agent]
                    - center_motion[agent]
                    - obstacle.effective_radius
                )
                min_obstacle = min(min_obstacle, clearance)
                if clearance < -1e-10:
                    return _invalid_plan(
                        np.asarray(centers), actions, radii,
                        "backup tube violates obstacle clearance",
                        (min_pair, min_obstacle, min_velocity, min_action, min_slew),
                        position_gain, velocity_gain,
                    )
        for agent, agent_certificate in enumerate(agents):
            for axis, axis_certificate in enumerate(agent_certificate.axes):
                velocity_radius = (
                    radius[agent, axis]
                    * velocity_support_coefficients[agent, axis]
                )
                interval_velocity_radius = (
                    velocity_radius
                    + bounds.sample_period
                    * (
                        params[agent].control_effectiveness[axis]
                        * (
                            radius[agent, axis]
                            * action_support_coefficients[agent, axis]
                            + position_gain * bounds.position_error_inf
                            + velocity_gain * bounds.velocity_error_inf
                        )
                        + params[agent].actual_drag[axis] * velocity_radius
                        + bounds.process_acceleration_inf
                    )
                )
                center_velocity_bound = (
                    abs(center[agent, 3 + axis])
                    + bounds.sample_period
                    * abs(nominal_acceleration[agent, axis])
                )
                clearance = component_limit - (
                    center_velocity_bound + interval_velocity_radius
                )
                min_velocity = min(min_velocity, clearance)
                if clearance < -1e-10:
                    return _invalid_plan(
                        np.asarray(centers), actions, radii,
                        "backup tube violates the velocity envelope",
                        (min_pair, min_obstacle, min_velocity, min_action, min_slew),
                        position_gain, velocity_gain,
                    )

        next_center = np.vstack(
            [
                rk4_step(center[index], nominal[index], bounds.sample_period, item)
                for index, item in enumerate(params)
            ]
        )
        next_radius = np.zeros_like(radius)
        for agent, agent_certificate in enumerate(agents):
            for axis, axis_certificate in enumerate(agent_certificate.axes):
                next_radius[agent, axis] = (
                    axis_certificate.contraction_factor * radius[agent, axis]
                    + axis_certificate.disturbance_radius
                )
        actions.append(nominal.copy())
        centers.append(next_center.copy())
        radii.append(next_radius.copy())
        center = next_center
        radius = next_radius
        previous_nominal = nominal

        if step + 1 < minimum_steps:
            continue
        terminal_contained = True
        terminal_rate = True
        for agent, agent_certificate in enumerate(agents):
            for axis, axis_certificate in enumerate(agent_certificate.axes):
                nominal_terminal = np.array([0.0, center[agent, 3 + axis]])
                center_p_norm = float(
                    np.sqrt(
                        nominal_terminal
                        @ axis_certificate.lyapunov_matrix
                        @ nominal_terminal
                    )
                )
                if (
                    center_p_norm + radius[agent, axis]
                    > axis_certificate.ellipsoid_radius + 1e-10
                ):
                    terminal_contained = False
                terminal_center_action = (
                    agent_certificate.equilibrium_action[axis]
                    - velocity_gain * center[agent, 3 + axis]
                )
                nominal_jump = abs(
                    terminal_center_action - previous_nominal[agent, axis]
                )
                if (
                    nominal_jump + axis_certificate.slew_bound
                    > params[agent].acceleration_rate_limit[axis]
                    * bounds.sample_period
                    + 1e-10
                ):
                    terminal_rate = False
        if terminal_contained and terminal_rate:
            anchors = center[:, :3].copy()
            terminal = _assemble_terminal_certificate(
                scenario,
                agents,
                anchors,
                position_gain,
                velocity_gain,
            )
            if not terminal.admitted:
                continue
            return FiniteHorizonBackupPlan(
                center_states=np.asarray(centers),
                nominal_actions=np.asarray(actions),
                tube_p_radii=np.asarray(radii),
                anchors=anchors,
                terminal_certificate=terminal,
                valid=True,
                reason="certified",
                minimum_pair_clearance=float(min_pair),
                minimum_obstacle_clearance=float(min_obstacle),
                minimum_velocity_clearance=float(min_velocity),
                minimum_action_clearance=float(min_action),
                minimum_slew_clearance=float(min_slew),
                position_gain=position_gain,
                velocity_gain=velocity_gain,
            )

    return _invalid_plan(
        np.asarray(centers),
        actions,
        radii,
        "maximum horizon reached before terminal containment",
        (min_pair, min_obstacle, min_velocity, min_action, min_slew),
        position_gain,
        velocity_gain,
    )


def build_aligned_backup_handoff(
    source_plan: FiniteHorizonBackupPlan,
    handoff_step: int,
    scenario: MultiUAVScenario,
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
    *,
    maximum_steps: int = 300,
    minimum_steps: int = 2,
    braking_gain: float = 2.0,
) -> CertifiedBackupHandoff:
    """Plan in the background for an exact future suffix handoff.

    The replacement starts from the source tube at ``handoff_step`` and uses
    exactly the source plan's command policy for its first sample.  Therefore
    installing it before that command is evaluated preserves the already
    certified predecessor-to-handoff slew transition.  A late result is not
    installable by :class:`FiniteHorizonBackupExecutor`.
    """

    if not source_plan.valid:
        raise ValueError("the source backup plan must be valid")
    if not 1 <= handoff_step < source_plan.horizon_steps:
        raise ValueError("handoff step must be inside the source transit suffix")
    replacement = build_finite_horizon_backup_plan(
        source_plan.center_states[handoff_step],
        source_plan.nominal_actions[handoff_step - 1],
        scenario,
        params,
        bounds,
        maximum_steps=maximum_steps,
        minimum_steps=minimum_steps,
        position_gain=source_plan.position_gain,
        velocity_gain=source_plan.velocity_gain,
        braking_gain=braking_gain,
        initial_tube_p_radii=source_plan.tube_p_radii[handoff_step],
        fixed_first_nominal_actions=source_plan.nominal_actions[handoff_step],
        certified_first_slew_clearance=max(
            0.0, source_plan.minimum_slew_clearance
        ),
    )
    return CertifiedBackupHandoff(source_plan, handoff_step, replacement)


def _nominal_admission_plan_generator(
    measured_states: Array,
    previous_actions: Array,
    candidate_actions: Array,
    scenario: MultiUAVScenario,
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
    *,
    maximum_steps: int = 300,
    minimum_steps: int = 2,
    position_gain: float = 2.0,
    velocity_gain: float = 2.0,
    braking_gain: float = 2.0,
    separation_gain: float = 2.0,
    computation_budget_ms: float | None = None,
    coordinated_targets: Array | None = None,
    coordinated_next_targets: Array | None = None,
    coordinated_active_agents: Array | None = None,
    coordinated_prefix_steps: int = 0,
    coordinated_switch_tolerance: float = 0.0,
    route_position_gain: float = 1.25,
    route_velocity_gain: float = 2.0,
    terminal_guidance_slack: float = 0.0,
    initial_tube_p_radii: Array | None = None,
    fixed_first_nominal_actions: Array | None = None,
    certified_first_slew_clearance: float | None = None,
) -> Generator[None, None, FiniteHorizonBackupPlan]:
    """Certify one proposed mission command followed by a safe backup suffix.

    Construction is synchronous with the supplied measurement.  The plan is
    recentered on that measurement, so its first affine correction is exactly
    zero and its first applied command equals ``candidate_actions``.  A valid
    return therefore admits that command and retains steps 1..H as the backup
    continuation for the next sample.
    """

    measured = np.asarray(measured_states, dtype=float)
    previous = np.asarray(previous_actions, dtype=float)
    candidate = np.asarray(candidate_actions, dtype=float)
    count = scenario.agent_count
    if (
        measured.shape != (count, 6)
        or previous.shape != (count, 3)
        or candidate.shape != (count, 3)
    ):
        raise ValueError("nominal admission arrays have invalid shapes")
    if computation_budget_ms is not None and computation_budget_ms < 0.0:
        raise ValueError("computation budget must be nonnegative")
    if coordinated_prefix_steps < 0:
        raise ValueError("coordinated prefix length must be nonnegative")
    if not np.isfinite(terminal_guidance_slack) or terminal_guidance_slack < 0.0:
        raise ValueError("terminal guidance slack must be finite and non-negative")
    coordinated = coordinated_prefix_steps > 0
    if coordinated:
        route_targets = np.asarray(coordinated_targets, dtype=float)
        route_next_targets = (
            route_targets.copy()
            if coordinated_next_targets is None
            else np.asarray(coordinated_next_targets, dtype=float)
        )
        active_agents = np.asarray(coordinated_active_agents, dtype=bool)
        if route_targets.shape != (count, 3) or not np.all(
            np.isfinite(route_targets)
        ):
            raise ValueError("coordinated targets must be finite with shape (N,3)")
        if route_next_targets.shape != (count, 3) or not np.all(
            np.isfinite(route_next_targets)
        ):
            raise ValueError("coordinated next targets must be finite with shape (N,3)")
        if not np.isfinite(coordinated_switch_tolerance) or coordinated_switch_tolerance < 0.0:
            raise ValueError("coordinated switch tolerance must be finite and nonnegative")
        if active_agents.shape != (count,) or not np.any(active_agents):
            raise ValueError("a coordinated prefix needs at least one active agent")
        if (
            not np.isfinite(route_position_gain)
            or route_position_gain <= 0.0
            or not np.isfinite(route_velocity_gain)
            or route_velocity_gain <= 0.0
        ):
            raise ValueError("route gains must be finite and positive")
    else:
        route_targets = np.zeros((count, 3))
        route_next_targets = np.zeros((count, 3))
        active_agents = np.zeros(count, dtype=bool)
    planning_started = perf_counter()
    (
        agents,
        action_coefficients,
        position_coefficients,
        velocity_coefficients,
        initial_radii,
    ) = _planner_static_data(
        params, bounds, position_gain, velocity_gain
    )
    aligned_replacement = any(
        item is not None
        for item in (
            initial_tube_p_radii,
            fixed_first_nominal_actions,
            certified_first_slew_clearance,
        )
    )
    if aligned_replacement and any(
        item is None
        for item in (
            initial_tube_p_radii,
            fixed_first_nominal_actions,
            certified_first_slew_clearance,
        )
    ):
        raise ValueError(
            "aligned replacement requires initial radii, first actions, and slew clearance"
        )
    if initial_tube_p_radii is not None:
        inherited_radii = np.asarray(initial_tube_p_radii, dtype=float)
        if (
            inherited_radii.shape != (count, 3)
            or np.any(inherited_radii < 0.0)
            or not np.all(np.isfinite(inherited_radii))
        ):
            raise ValueError(
                "initial tube radii must be finite, nonnegative, and shaped (N,3)"
            )
        initial_radii = inherited_radii.copy()
    fixed_first = (
        None
        if fixed_first_nominal_actions is None
        else np.asarray(fixed_first_nominal_actions, dtype=float)
    )
    if fixed_first is not None and (
        fixed_first.shape != (count, 3)
        or not np.all(np.isfinite(fixed_first))
        or not np.allclose(fixed_first, candidate, rtol=0.0, atol=1e-12)
    ):
        raise ValueError(
            "fixed first actions must be finite, shaped (N,3), and equal the candidate"
        )
    if certified_first_slew_clearance is not None and (
        not np.isfinite(certified_first_slew_clearance)
        or certified_first_slew_clearance < -1e-10
    ):
        raise ValueError("the inherited first slew transition must be certified")
    slew_clearance = (
        float(certified_first_slew_clearance)
        if certified_first_slew_clearance is not None
        else min(
            float(
                np.min(
                    item.acceleration_rate_limit * bounds.sample_period
                    - np.abs(candidate[index] - previous[index])
                )
            )
            for index, item in enumerate(params)
        )
    )
    if slew_clearance < -1e-10:
        raise ValueError(
            "candidate command violates the current slew box "
            f"(minimum clearance {slew_clearance:.6g})"
        )
    effective_minimum_steps = max(minimum_steps, coordinated_prefix_steps)
    if maximum_steps < effective_minimum_steps or minimum_steps < 1:
        raise ValueError("backup horizon bounds are invalid")

    acceleration_limits = np.vstack(
        [item.acceleration_limit for item in params]
    )
    rate_steps = np.vstack(
        [item.acceleration_rate_limit * bounds.sample_period for item in params]
    )
    effectiveness = np.vstack(
        [item.control_effectiveness for item in params]
    )
    drag = np.vstack([item.actual_drag for item in params])
    wind = np.vstack([item.wind_acceleration for item in params])
    equilibrium = np.vstack([item.equilibrium_action for item in agents])
    contraction = np.asarray(
        [
            [axis.contraction_factor for axis in item.axes]
            for item in agents
        ]
    )
    disturbance = np.asarray(
        [
            [axis.disturbance_radius for axis in item.axes]
            for item in agents
        ]
    )
    feedback_slew = np.asarray(
        [[axis.slew_bound for axis in item.axes] for item in agents]
    )
    ellipsoid_radius = np.asarray(
        [[axis.ellipsoid_radius for axis in item.axes] for item in agents]
    )
    terminal_velocity_p = np.asarray(
        [
            [np.sqrt(axis.lyapunov_matrix[1, 1]) for axis in item.axes]
            for item in agents
        ]
    )
    nominal_rate = rate_steps - feedback_slew
    if np.any(nominal_rate <= 0.0):
        return _invalid_plan(
            measured[None, :, :],
            [],
            [initial_radii],
            "feedback slew leaves no nominal slew authority",
            (np.inf, np.inf, np.inf, np.inf, float(np.min(nominal_rate))),
            position_gain,
            velocity_gain,
        )

    position_velocity = np.zeros((len(params), 3))
    velocity_multiplier = np.zeros((len(params), 3))
    input_position = np.zeros((len(params), 3))
    input_velocity = np.zeros((len(params), 3))
    for agent, item in enumerate(params):
        for axis in range(3):
            plant, input_vector = _rk4_axis_coefficients(
                float(item.actual_drag[axis]), bounds.sample_period
            )
            position_velocity[agent, axis] = plant[0, 1]
            velocity_multiplier[agent, axis] = plant[1, 1]
            input_position[agent, axis] = input_vector[0]
            input_velocity[agent, axis] = input_vector[1]

    centers = np.zeros((maximum_steps + 1, len(params), 6))
    exponents = np.arange(maximum_steps + 1, dtype=float)[:, None, None]
    powers = contraction[None, :, :] ** exponents
    steady_radii = disturbance / (1.0 - contraction)
    radii = (
        steady_radii[None, :, :]
        + (initial_radii - steady_radii)[None, :, :] * powers
    )
    actions = np.zeros((maximum_steps, len(params), 3))
    action_clearance = np.zeros_like(actions)
    slew_clearance_values = np.zeros_like(actions)
    centers[0] = measured
    measurement_action = (
        position_gain * bounds.position_error_inf
        + velocity_gain * bounds.velocity_error_inf
    )
    full_terminal_radius = np.asarray(
        [item.interval_position_norm_radius for item in agents]
    )
    if separation_gain < 0.0:
        raise ValueError("separation gain must be nonnegative")
    generated_steps = maximum_steps
    previous_nominal = previous.copy()
    pair_indices_for_guidance = [
        (first, second)
        for first in range(scenario.agent_count)
        for second in range(first + 1, scenario.agent_count)
    ]
    terminal_pair_required = (
        scenario.minimum_separation
        + full_terminal_radius[:, None]
        + full_terminal_radius[None, :]
    )
    guidance_pair_required = terminal_pair_required + terminal_guidance_slack
    upper_pair_mask = np.triu(
        np.ones((scenario.agent_count, scenario.agent_count), dtype=bool), k=1
    )
    planned_route_targets = route_targets.copy()
    route_switched = np.zeros(count, dtype=bool)
    for step in range(maximum_steps):
        action_limit = acceleration_limits - (
            radii[step] * action_coefficients + measurement_action
        )
        if np.any(action_limit <= 0.0):
            return _invalid_plan(
                centers[: step + 1],
                list(actions[:step]),
                list(radii[: step + 1]),
                "affine feedback exhausts the acceleration limit",
                (np.inf, np.inf, np.inf, float(np.min(action_limit)), np.inf),
                position_gain,
                velocity_gain,
            )
        if step == 0:
            nominal = candidate.copy()
            if np.any(np.abs(nominal) > action_limit + 1e-10):
                return _invalid_plan(
                    centers[:1],
                    [],
                    [radii[0]],
                    "admitted first action violates the acceleration reserve",
                    (
                        np.inf,
                        np.inf,
                        np.inf,
                        float(np.min(action_limit - np.abs(nominal))),
                        slew_clearance,
                    ),
                    position_gain,
                    velocity_gain,
                )
            slew_clearance_values[0] = slew_clearance
        else:
            desired = equilibrium - braking_gain * centers[step, :, 3:]
            if coordinated and step < coordinated_prefix_steps:
                switch = (
                    active_agents
                    & ~route_switched
                    & (
                        np.linalg.norm(
                            centers[step, :, :3] - route_targets, axis=1
                        )
                        <= coordinated_switch_tolerance
                    )
                )
                planned_route_targets[switch] = route_next_targets[switch]
                route_switched[switch] = True
                desired[active_agents] = (
                    equilibrium[active_agents]
                    + route_position_gain
                    * (
                        planned_route_targets[active_agents]
                        - centers[step, active_agents, :3]
                    )
                    - route_velocity_gain
                    * centers[step, active_agents, 3:]
                )
            stopping_points = (
                centers[step, :, :3]
                + centers[step, :, 3:] / max(braking_gain, 1e-12)
            )
            pair_difference = (
                stopping_points[:, None, :] - stopping_points[None, :, :]
            )
            pair_distance = np.linalg.norm(pair_difference, axis=2)
            pair_deficit = np.maximum(
                guidance_pair_required - pair_distance, 0.0
            )
            np.fill_diagonal(pair_deficit, 0.0)
            pair_direction = np.divide(
                pair_difference,
                pair_distance[:, :, None],
                out=np.zeros_like(pair_difference),
                where=pair_distance[:, :, None] > 1e-9,
            )
            desired += separation_gain * np.sum(
                pair_deficit[:, :, None] * pair_direction, axis=1
            )
            for obstacle in scenario.obstacles:
                obstacle_difference = stopping_points - obstacle.center
                obstacle_distance = np.linalg.norm(obstacle_difference, axis=1)
                obstacle_deficit = np.maximum(
                    obstacle.effective_radius
                    + full_terminal_radius
                    + terminal_guidance_slack
                    - obstacle_distance,
                    0.0,
                )
                obstacle_direction = np.divide(
                    obstacle_difference,
                    obstacle_distance[:, None],
                    out=np.zeros_like(obstacle_difference),
                    where=obstacle_distance[:, None] > 1e-9,
                )
                desired += (
                    separation_gain
                    * obstacle_deficit[:, None]
                    * obstacle_direction
                )
            transition_deviation = (
                radii[step] * action_coefficients + measurement_action
                if step == 1 and not aligned_replacement
                else feedback_slew
            )
            transition_rate = rate_steps - transition_deviation
            if np.any(transition_rate <= 0.0):
                return _invalid_plan(
                    centers[: step + 1],
                    list(actions[:step]),
                    list(radii[: step + 1]),
                    "feedback leaves no slew authority after the admitted command",
                    (
                        np.inf,
                        np.inf,
                        np.inf,
                        np.inf,
                        float(np.min(transition_rate)),
                    ),
                    position_gain,
                    velocity_gain,
                )
            lower = np.maximum(-action_limit, previous_nominal - transition_rate)
            upper = np.minimum(action_limit, previous_nominal + transition_rate)
            nominal = np.clip(desired, lower, upper)
            slew_clearance_values[step] = rate_steps - (
                np.abs(nominal - previous_nominal) + transition_deviation
            )
        actions[step] = nominal
        action_clearance[step] = action_limit - np.abs(nominal)
        acceleration = effectiveness * nominal + wind
        centers[step + 1, :, :3] = (
            centers[step, :, :3]
            + position_velocity * centers[step, :, 3:]
            + input_position * acceleration
        )
        centers[step + 1, :, 3:] = (
            velocity_multiplier * centers[step, :, 3:]
            + input_velocity * acceleration
        )
        previous_nominal = nominal

        if (
            computation_budget_ms is not None
            and 1000.0 * (perf_counter() - planning_started)
            >= computation_budget_ms
        ):
            return _invalid_plan(
                centers[: step + 2],
                list(actions[: step + 1]),
                list(radii[: step + 2]),
                "planning deadline exceeded",
                (np.inf, np.inf, np.inf, np.inf, np.inf),
                position_gain,
                velocity_gain,
            )

        if step + 1 >= effective_minimum_steps:
            terminal_contained_now = bool(
                np.all(
                    np.abs(centers[step + 1, :, 3:]) * terminal_velocity_p
                    + radii[step + 1]
                    <= ellipsoid_radius + 1e-10
                )
            )
            terminal_rate_now = bool(
                np.all(
                    np.abs(
                        equilibrium
                        - velocity_gain * centers[step + 1, :, 3:]
                        - nominal
                    )
                    + feedback_slew
                    <= rate_steps + 1e-10
                )
            )
            if terminal_contained_now and terminal_rate_now:
                anchors_now = centers[step + 1, :, :3]
                anchor_difference = (
                    anchors_now[:, None, :] - anchors_now[None, :, :]
                )
                anchor_distance = np.linalg.norm(anchor_difference, axis=2)
                geometry_ok = bool(
                    np.all(
                        anchor_distance[upper_pair_mask]
                        >= terminal_pair_required[upper_pair_mask] - 1e-12
                    )
                )
                for obstacle in scenario.obstacles:
                    geometry_ok &= bool(
                        np.all(
                            np.linalg.norm(
                                anchors_now - obstacle.center, axis=1
                            )
                            >= obstacle.effective_radius
                            + full_terminal_radius
                            - 1e-12
                        )
                    )
                if geometry_ok:
                    generated_steps = step + 1
                    yield None
                    break
        yield None

    centers = centers[: generated_steps + 1]
    radii = radii[: generated_steps + 1]
    actions = actions[:generated_steps]
    action_clearance = action_clearance[:generated_steps]
    slew_clearance_values = slew_clearance_values[:generated_steps]

    state_radii = radii[:-1]
    velocities = centers[:-1, :, 3:]
    position_radius = state_radii * position_coefficients
    velocity_radius = state_radii * velocity_coefficients
    action_deviation = state_radii * action_coefficients + measurement_action
    acceleration_radius = (
        effectiveness[None, :, :] * action_deviation
        + drag[None, :, :] * velocity_radius
        + bounds.process_acceleration_inf
    )
    interval_axis_radius = (
        position_radius
        + bounds.sample_period * velocity_radius
        + 0.5 * bounds.sample_period**2 * acceleration_radius
    )
    interval_radius = np.linalg.norm(interval_axis_radius, axis=2)
    nominal_acceleration = (
        effectiveness[None, :, :] * actions
        - drag[None, :, :] * velocities
        + wind[None, :, :]
    )
    center_motion = (
        np.linalg.norm(velocities, axis=2) * bounds.sample_period
        + 0.5
        * bounds.sample_period**2
        * np.linalg.norm(nominal_acceleration, axis=2)
    )

    pair_indices = list(
        (first, second)
        for first in range(scenario.agent_count)
        for second in range(first + 1, scenario.agent_count)
    )
    if pair_indices:
        pair_clearances = np.column_stack(
            [
                np.linalg.norm(
                    centers[:-1, first, :3] - centers[:-1, second, :3],
                    axis=1,
                )
                - interval_radius[:, first]
                - interval_radius[:, second]
                - center_motion[:, first]
                - center_motion[:, second]
                - scenario.minimum_separation
                for first, second in pair_indices
            ]
        )
        pair_safe = np.all(pair_clearances >= -1e-10, axis=1)
    else:
        pair_clearances = np.full((generated_steps, 0), np.inf)
        pair_safe = np.ones(generated_steps, dtype=bool)

    obstacle_columns: list[Array] = []
    for agent in range(scenario.agent_count):
        for obstacle in scenario.obstacles:
            obstacle_columns.append(
                np.linalg.norm(
                    centers[:-1, agent, :3] - obstacle.center,
                    axis=1,
                )
                - interval_radius[:, agent]
                - center_motion[:, agent]
                - obstacle.effective_radius
            )
    if obstacle_columns:
        obstacle_clearances = np.column_stack(obstacle_columns)
        obstacle_safe = np.all(obstacle_clearances >= -1e-10, axis=1)
    else:
        obstacle_clearances = np.full((generated_steps, 0), np.inf)
        obstacle_safe = np.ones(generated_steps, dtype=bool)

    interval_velocity_radius = (
        velocity_radius + bounds.sample_period * acceleration_radius
    )
    center_velocity_bound = (
        np.abs(velocities)
        + bounds.sample_period * np.abs(nominal_acceleration)
    )
    velocity_clearances = (
        bounds.velocity_norm_bound / np.sqrt(3.0)
        - center_velocity_bound
        - interval_velocity_radius
    )
    step_safe = (
        pair_safe
        & obstacle_safe
        & np.all(velocity_clearances >= -1e-10, axis=(1, 2))
        & np.all(action_clearance >= -1e-10, axis=(1, 2))
        & np.all(slew_clearance_values >= -1e-10, axis=(1, 2))
    )
    prefix_safe = np.logical_and.accumulate(step_safe)

    terminal_centers = centers[1:]
    terminal_radii = radii[1:]
    terminal_contained = np.all(
        np.abs(terminal_centers[:, :, 3:]) * terminal_velocity_p[None, :, :]
        + terminal_radii
        <= ellipsoid_radius[None, :, :] + 1e-10,
        axis=(1, 2),
    )
    terminal_rate = np.all(
        np.abs(
            equilibrium[None, :, :]
            - velocity_gain * terminal_centers[:, :, 3:]
            - actions
        )
        + feedback_slew[None, :, :]
        <= rate_steps[None, :, :] + 1e-10,
        axis=(1, 2),
    )
    terminal_geometry = np.ones(generated_steps, dtype=bool)
    for first, second in pair_indices:
        terminal_geometry &= (
            np.linalg.norm(
                terminal_centers[:, first, :3]
                - terminal_centers[:, second, :3],
                axis=1,
            )
            - full_terminal_radius[first]
            - full_terminal_radius[second]
            - scenario.minimum_separation
            >= -1e-12
        )
    for agent in range(scenario.agent_count):
        for obstacle in scenario.obstacles:
            terminal_geometry &= (
                np.linalg.norm(
                    terminal_centers[:, agent, :3] - obstacle.center,
                    axis=1,
                )
                - full_terminal_radius[agent]
                - obstacle.effective_radius
                >= -1e-12
            )
    terminal_valid = terminal_contained & terminal_rate & terminal_geometry
    terminal_valid[: effective_minimum_steps - 1] = False
    candidates = np.flatnonzero(prefix_safe & terminal_valid)

    if candidates.size == 0:
        unsafe = np.flatnonzero(~step_safe)
        checked_steps = int(unsafe[0] + 1) if unsafe.size else generated_steps
        prefix = slice(0, checked_steps)
        minimum_pair = (
            float(np.min(pair_clearances[prefix]))
            if pair_clearances.shape[1]
            else np.inf
        )
        minimum_obstacle = (
            float(np.min(obstacle_clearances[prefix]))
            if obstacle_clearances.shape[1]
            else np.inf
        )
        minima = (
            minimum_pair,
            minimum_obstacle,
            float(np.min(velocity_clearances[prefix])),
            float(np.min(action_clearance[prefix])),
            float(np.min(slew_clearance_values[prefix])),
        )
        if unsafe.size:
            failed = int(unsafe[0])
            if pair_clearances.shape[1] and np.min(pair_clearances[failed]) < -1e-10:
                reason = "backup tube violates pairwise clearance"
            elif obstacle_clearances.shape[1] and np.min(obstacle_clearances[failed]) < -1e-10:
                reason = "backup tube violates obstacle clearance"
            elif np.min(velocity_clearances[failed]) < -1e-10:
                reason = "backup tube violates the velocity envelope"
            elif np.min(action_clearance[failed]) < -1e-10:
                reason = "backup tube violates the acceleration limit"
            else:
                reason = "backup tube violates the acceleration slew limit"
        else:
            reason = "maximum horizon reached before terminal containment"
        return _invalid_plan(
            centers[: checked_steps + 1],
            list(actions[:checked_steps]),
            list(radii[: checked_steps + 1]),
            reason,
            minima,
            position_gain,
            velocity_gain,
        )

    horizon = int(candidates[0] + 1)
    prefix = slice(0, horizon)
    anchors = centers[horizon, :, :3].copy()
    terminal = _assemble_terminal_certificate(
        scenario, agents, anchors, position_gain, velocity_gain
    )
    if not terminal.admitted:
        raise RuntimeError("vectorized terminal geometry check disagrees with assembly")
    return FiniteHorizonBackupPlan(
        center_states=centers[: horizon + 1].copy(),
        nominal_actions=actions[:horizon].copy(),
        tube_p_radii=radii[: horizon + 1].copy(),
        anchors=anchors,
        terminal_certificate=terminal,
        valid=True,
        reason="certified",
        minimum_pair_clearance=(
            float(np.min(pair_clearances[prefix]))
            if pair_clearances.shape[1]
            else np.inf
        ),
        minimum_obstacle_clearance=(
            float(np.min(obstacle_clearances[prefix]))
            if obstacle_clearances.shape[1]
            else np.inf
        ),
        minimum_velocity_clearance=float(np.min(velocity_clearances[prefix])),
        minimum_action_clearance=float(np.min(action_clearance[prefix])),
        minimum_slew_clearance=float(np.min(slew_clearance_values[prefix])),
        position_gain=position_gain,
        velocity_gain=velocity_gain,
    )


def build_nominal_admission_plan(
    measured_states: Array,
    previous_actions: Array,
    candidate_actions: Array,
    scenario: MultiUAVScenario,
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
    *,
    maximum_steps: int = 300,
    minimum_steps: int = 2,
    position_gain: float = 2.0,
    velocity_gain: float = 2.0,
    braking_gain: float = 2.0,
    separation_gain: float = 2.0,
    computation_budget_ms: float | None = None,
    coordinated_targets: Array | None = None,
    coordinated_next_targets: Array | None = None,
    coordinated_active_agents: Array | None = None,
    coordinated_prefix_steps: int = 0,
    coordinated_switch_tolerance: float = 0.0,
    route_position_gain: float = 1.25,
    route_velocity_gain: float = 2.0,
    terminal_guidance_slack: float = 0.0,
    initial_tube_p_radii: Array | None = None,
    fixed_first_nominal_actions: Array | None = None,
    certified_first_slew_clearance: float | None = None,
) -> FiniteHorizonBackupPlan:
    """Build and certify a nominal-admission plan synchronously."""

    generator = _nominal_admission_plan_generator(
        measured_states,
        previous_actions,
        candidate_actions,
        scenario,
        params,
        bounds,
        maximum_steps=maximum_steps,
        minimum_steps=minimum_steps,
        position_gain=position_gain,
        velocity_gain=velocity_gain,
        braking_gain=braking_gain,
        separation_gain=separation_gain,
        computation_budget_ms=computation_budget_ms,
        coordinated_targets=coordinated_targets,
        coordinated_next_targets=coordinated_next_targets,
        coordinated_active_agents=coordinated_active_agents,
        coordinated_prefix_steps=coordinated_prefix_steps,
        coordinated_switch_tolerance=coordinated_switch_tolerance,
        route_position_gain=route_position_gain,
        route_velocity_gain=route_velocity_gain,
        terminal_guidance_slack=terminal_guidance_slack,
        initial_tube_p_radii=initial_tube_p_radii,
        fixed_first_nominal_actions=fixed_first_nominal_actions,
        certified_first_slew_clearance=certified_first_slew_clearance,
    )
    while True:
        try:
            next(generator)
        except StopIteration as completed:
            return completed.value


def build_measurement_conditioned_tube_reset(
    source_plan: FiniteHorizonBackupPlan,
    source_step: int,
    measured_states: Array,
    previous_actions: Array,
    scenario: MultiUAVScenario,
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
    *,
    maximum_steps: int = 300,
    braking_gain: float = 3.0,
    separation_gain: float = 2.0,
    computation_budget_ms: float | None = None,
) -> MeasurementConditionedTubeReset:
    """Certify a fresh measurement tube while preserving the source command."""

    if not source_plan.valid:
        raise ValueError("the source backup plan must be valid")
    if not 0 <= source_step < source_plan.horizon_steps:
        raise ValueError("the reset step must be inside the source transit suffix")
    measured = np.asarray(measured_states, dtype=float).copy()
    previous = np.asarray(previous_actions, dtype=float).copy()
    count = scenario.agent_count
    if measured.shape != (count, 6) or previous.shape != (count, 3):
        raise ValueError("reset snapshots have invalid shapes")
    consistent = source_plan.measured_tube_consistency(
        source_step, measured, bounds
    )
    if not consistent:
        raise ValueError("the reset measurement is inconsistent with the source tube")
    command = source_plan.action(source_step, measured)
    measurement_initial_radii = _planner_static_data(
        params,
        bounds,
        source_plan.position_gain,
        source_plan.velocity_gain,
    )[4].copy()
    replacement = build_nominal_admission_plan(
        measured,
        previous,
        command,
        scenario,
        params,
        bounds,
        maximum_steps=maximum_steps,
        minimum_steps=2,
        position_gain=source_plan.position_gain,
        velocity_gain=source_plan.velocity_gain,
        braking_gain=braking_gain,
        separation_gain=separation_gain,
        computation_budget_ms=computation_budget_ms,
    )
    return MeasurementConditionedTubeReset(
        source_plan=source_plan,
        source_step=source_step,
        measured_states=measured,
        previous_actions=previous,
        source_command=command.copy(),
        measurement_initial_p_radii=measurement_initial_radii,
        source_measurement_consistent=consistent,
        replacement_plan=replacement,
    )


def build_measurement_conditioned_suffix_tube_reset(
    source_plan: FiniteHorizonBackupPlan,
    source_step: int,
    measured_states: Array,
    previous_actions: Array,
    scenario: MultiUAVScenario,
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
) -> MeasurementConditionedTubeReset:
    """Shrink the active source suffix tube using one bounded measurement.

    The nominal centers, actions, gains, and terminal certificate are unchanged.
    The measurement-error box must fit inside a smaller ellipsoid about the
    current source center.  Monotone tube propagation then keeps every new
    radius no larger than the already-certified source suffix radius.
    """

    if not source_plan.valid:
        raise ValueError("the source backup plan must be valid")
    if not 0 <= source_step < source_plan.horizon_steps:
        raise ValueError("the reset step must be inside the source transit suffix")
    measured = np.asarray(measured_states, dtype=float).copy()
    previous = np.asarray(previous_actions, dtype=float).copy()
    count = scenario.agent_count
    if measured.shape != (count, 6) or previous.shape != (count, 3):
        raise ValueError("reset snapshots have invalid shapes")
    consistent = source_plan.measured_tube_consistency(
        source_step, measured, bounds
    )
    if not consistent:
        raise ValueError("the reset measurement is inconsistent with the source tube")
    agents = _planner_static_data(
        params,
        bounds,
        source_plan.position_gain,
        source_plan.velocity_gain,
    )[0]
    error_corners = np.asarray(
        list(product((-1.0, 1.0), repeat=2)), dtype=float
    ) * np.array([bounds.position_error_inf, bounds.velocity_error_inf])
    source_center = source_plan.center_states[source_step]
    conditioned_radii = np.zeros((count, 3))
    for agent, agent_certificate in enumerate(agents):
        for axis, axis_certificate in enumerate(agent_certificate.axes):
            measured_offset = np.array(
                [
                    measured[agent, axis] - source_center[agent, axis],
                    measured[agent, 3 + axis] - source_center[agent, 3 + axis],
                ]
            )
            conditioned_radii[agent, axis] = max(
                float(
                    np.sqrt(
                        (measured_offset + corner)
                        @ axis_certificate.lyapunov_matrix
                        @ (measured_offset + corner)
                    )
                )
                for corner in error_corners
            )
    if np.any(
        conditioned_radii
        > source_plan.tube_p_radii[source_step] + 1e-10
    ):
        raise ValueError(
            "the full measurement-error box is not contained in the source tube"
        )
    contraction = np.asarray(
        [
            [axis.contraction_factor for axis in item.axes]
            for item in agents
        ]
    )
    disturbance = np.asarray(
        [
            [axis.disturbance_radius for axis in item.axes]
            for item in agents
        ]
    )
    remaining = source_plan.horizon_steps - source_step
    exponents = np.arange(remaining + 1, dtype=float)[:, None, None]
    steady_radii = disturbance / (1.0 - contraction)
    radii = (
        steady_radii[None, :, :]
        + (conditioned_radii - steady_radii)[None, :, :]
        * contraction[None, :, :] ** exponents
    )
    source_suffix_radii = source_plan.tube_p_radii[source_step:].copy()
    if np.any(radii > source_suffix_radii + 1e-10):
        raise RuntimeError("conditioned tube propagation is not monotone")
    replacement = replace(
        source_plan,
        center_states=source_plan.center_states[source_step:].copy(),
        nominal_actions=source_plan.nominal_actions[source_step:].copy(),
        tube_p_radii=radii,
        reason="certified measurement-conditioned suffix tube shrink",
        mission_prefix_steps=max(
            0, source_plan.mission_prefix_steps - source_step
        ),
    )
    command = source_plan.action(source_step, measured)
    return MeasurementConditionedTubeReset(
        source_plan=source_plan,
        source_step=source_step,
        measured_states=measured,
        previous_actions=previous,
        source_command=command.copy(),
        measurement_initial_p_radii=conditioned_radii,
        source_measurement_consistent=consistent,
        replacement_plan=replacement,
        measurement_centered=False,
    )


def build_coordinated_backup_plan(
    measured_states: Array,
    previous_actions: Array,
    candidate_actions: Array,
    targets: Array,
    active_agents: Array,
    scenario: MultiUAVScenario,
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
    *,
    mission_prefix_steps: int = 25,
    maximum_steps: int = 300,
    position_gain: float = 2.0,
    velocity_gain: float = 2.0,
    braking_gain: float = 3.0,
    separation_gain: float = 2.0,
    route_position_gain: float = 1.25,
    route_velocity_gain: float = 2.0,
    terminal_guidance_slack: float = 0.0,
    computation_budget_ms: float | None = None,
    next_targets: Array | None = None,
    switch_tolerance: float = 0.0,
    initial_tube_p_radii: Array | None = None,
    fixed_first_nominal_actions: Array | None = None,
    certified_first_slew_clearance: float | None = None,
) -> FiniteHorizonBackupPlan:
    """Certify a reusable coordinated route prefix and safe stopping suffix.

    The fixed active cohort follows the supplied route targets for several
    samples while all other agents brake.  The complete affine tube, including
    the subsequent joint stop and invariant hover handoff, is checked by the
    same certificate used for one-command admission.
    """

    plan = build_nominal_admission_plan(
        measured_states,
        previous_actions,
        candidate_actions,
        scenario,
        params,
        bounds,
        maximum_steps=maximum_steps,
        minimum_steps=2,
        position_gain=position_gain,
        velocity_gain=velocity_gain,
        braking_gain=braking_gain,
        separation_gain=separation_gain,
        computation_budget_ms=computation_budget_ms,
        coordinated_targets=targets,
        coordinated_next_targets=next_targets,
        coordinated_active_agents=active_agents,
        coordinated_prefix_steps=mission_prefix_steps,
        coordinated_switch_tolerance=switch_tolerance,
        route_position_gain=route_position_gain,
        route_velocity_gain=route_velocity_gain,
        terminal_guidance_slack=terminal_guidance_slack,
        initial_tube_p_radii=initial_tube_p_radii,
        fixed_first_nominal_actions=fixed_first_nominal_actions,
        certified_first_slew_clearance=certified_first_slew_clearance,
    )
    return replace(
        plan,
        mission_prefix_steps=(
            min(mission_prefix_steps, plan.horizon_steps) if plan.valid else 0
        ),
    )


def build_aligned_coordinated_handoff(
    source_plan: FiniteHorizonBackupPlan,
    handoff_step: int,
    targets: Array,
    active_agents: Array,
    scenario: MultiUAVScenario,
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
    *,
    mission_prefix_steps: int = 25,
    maximum_steps: int = 300,
    braking_gain: float = 3.0,
    separation_gain: float = 2.0,
    route_position_gain: float = 1.25,
    route_velocity_gain: float = 2.0,
    terminal_guidance_slack: float = 0.0,
    next_targets: Array | None = None,
    switch_tolerance: float = 0.0,
) -> CertifiedBackupHandoff:
    """Build a coordinated replacement for one exact future suffix step."""

    if not source_plan.valid:
        raise ValueError("the source backup plan must be valid")
    if not 1 <= handoff_step < source_plan.horizon_steps:
        raise ValueError("handoff step must be inside the source transit suffix")
    replacement = build_coordinated_backup_plan(
        source_plan.center_states[handoff_step],
        source_plan.nominal_actions[handoff_step - 1],
        source_plan.nominal_actions[handoff_step],
        targets,
        active_agents,
        scenario,
        params,
        bounds,
        mission_prefix_steps=mission_prefix_steps,
        maximum_steps=maximum_steps,
        position_gain=source_plan.position_gain,
        velocity_gain=source_plan.velocity_gain,
        braking_gain=braking_gain,
        separation_gain=separation_gain,
        route_position_gain=route_position_gain,
        route_velocity_gain=route_velocity_gain,
        terminal_guidance_slack=terminal_guidance_slack,
        next_targets=next_targets,
        switch_tolerance=switch_tolerance,
        initial_tube_p_radii=source_plan.tube_p_radii[handoff_step],
        fixed_first_nominal_actions=source_plan.nominal_actions[handoff_step],
        certified_first_slew_clearance=max(
            0.0, source_plan.minimum_slew_clearance
        ),
    )
    return CertifiedBackupHandoff(source_plan, handoff_step, replacement)


@dataclass
class IncrementalCoordinatedHandoffBuilder:
    """Carry one aligned coordinated-plan construction across samples.

    Each :meth:`advance` call executes no more than ``expansion_quota`` nominal
    horizon expansions.  Certification runs after the final expansion and is
    timed in the same call.  The source plan remains immutable throughout.
    """

    source_plan: FiniteHorizonBackupPlan
    handoff_step: int
    targets: Array
    active_agents: Array
    target_generation: int
    scenario: MultiUAVScenario
    params: Sequence[UAVParams]
    bounds: RobustSampledDataBounds
    next_targets: Array | None = None
    switch_tolerance: float = 0.0
    mission_prefix_steps: int = 25
    maximum_steps: int = 300
    expansion_quota: int = 16
    braking_gain: float = 3.0
    separation_gain: float = 2.0
    route_position_gain: float = 1.25
    route_velocity_gain: float = 2.0
    terminal_guidance_slack: float = 0.0
    total_expansions: int = field(default=0, init=False)
    advance_calls: int = field(default=0, init=False)
    last_advance_expansions: int = field(default=0, init=False)
    last_advance_ms: float = field(default=0.0, init=False)
    maximum_advance_ms: float = field(default=0.0, init=False)
    handoff: CertifiedBackupHandoff | None = field(default=None, init=False)
    _generator: Generator[None, None, FiniteHorizonBackupPlan] = field(
        init=False, repr=False
    )

    def __post_init__(self) -> None:
        if not self.source_plan.valid:
            raise ValueError("the source backup plan must be valid")
        if not 1 <= self.handoff_step < self.source_plan.horizon_steps:
            raise ValueError("handoff step must be inside the source transit suffix")
        if self.expansion_quota < 1:
            raise ValueError("the incremental expansion quota must be positive")
        self.targets = np.asarray(self.targets, dtype=float).copy()
        self.next_targets = (
            self.targets.copy()
            if self.next_targets is None
            else np.asarray(self.next_targets, dtype=float).copy()
        )
        self.active_agents = np.asarray(self.active_agents, dtype=bool).copy()
        count = self.scenario.agent_count
        if self.targets.shape != (count, 3) or not np.all(np.isfinite(self.targets)):
            raise ValueError("targets must be finite with shape (N,3)")
        if self.next_targets.shape != (count, 3) or not np.all(
            np.isfinite(self.next_targets)
        ):
            raise ValueError("next targets must be finite with shape (N,3)")
        if not np.isfinite(self.switch_tolerance) or self.switch_tolerance < 0.0:
            raise ValueError("switch tolerance must be finite and nonnegative")
        if self.active_agents.shape != (count,) or not np.any(self.active_agents):
            raise ValueError("at least one coordinated agent must be active")
        self.params = tuple(self.params)
        self._generator = _nominal_admission_plan_generator(
            self.source_plan.center_states[self.handoff_step],
            self.source_plan.nominal_actions[self.handoff_step - 1],
            self.source_plan.nominal_actions[self.handoff_step],
            self.scenario,
            self.params,
            self.bounds,
            maximum_steps=self.maximum_steps,
            minimum_steps=2,
            position_gain=self.source_plan.position_gain,
            velocity_gain=self.source_plan.velocity_gain,
            braking_gain=self.braking_gain,
            separation_gain=self.separation_gain,
            coordinated_targets=self.targets,
            coordinated_next_targets=self.next_targets,
            coordinated_active_agents=self.active_agents,
            coordinated_prefix_steps=self.mission_prefix_steps,
            coordinated_switch_tolerance=self.switch_tolerance,
            route_position_gain=self.route_position_gain,
            route_velocity_gain=self.route_velocity_gain,
            terminal_guidance_slack=self.terminal_guidance_slack,
            initial_tube_p_radii=self.source_plan.tube_p_radii[self.handoff_step],
            fixed_first_nominal_actions=self.source_plan.nominal_actions[
                self.handoff_step
            ],
            certified_first_slew_clearance=max(
                0.0, self.source_plan.minimum_slew_clearance
            ),
        )

    @property
    def complete(self) -> bool:
        return self.handoff is not None

    @property
    def valid(self) -> bool:
        return self.handoff is not None and self.handoff.valid

    @property
    def reason(self) -> str:
        return (
            self.handoff.replacement_plan.reason
            if self.handoff is not None
            else "construction incomplete"
        )

    def advance(self) -> CertifiedBackupHandoff | None:
        """Advance by the frozen quota and return a result once complete."""

        if self.handoff is not None:
            self.last_advance_expansions = 0
            self.last_advance_ms = 0.0
            return self.handoff
        started = perf_counter()
        expanded = 0
        while expanded < self.expansion_quota:
            try:
                next(self._generator)
            except StopIteration as completed:
                replacement = completed.value
                replacement = replace(
                    replacement,
                    mission_prefix_steps=(
                        min(self.mission_prefix_steps, replacement.horizon_steps)
                        if replacement.valid
                        else 0
                    ),
                )
                self.handoff = CertifiedBackupHandoff(
                    self.source_plan, self.handoff_step, replacement
                )
                break
            expanded += 1
        elapsed = 1000.0 * (perf_counter() - started)
        self.total_expansions += expanded
        self.advance_calls += 1
        self.last_advance_expansions = expanded
        self.last_advance_ms = elapsed
        self.maximum_advance_ms = max(self.maximum_advance_ms, elapsed)
        return self.handoff

    def matches(
        self,
        targets: Array,
        active_agents: Array,
        target_generation: int,
        next_targets: Array | None = None,
    ) -> bool:
        """Return whether the frozen route request is still current."""

        return bool(
            target_generation == self.target_generation
            and np.array_equal(np.asarray(active_agents, dtype=bool), self.active_agents)
            and np.allclose(
                np.asarray(targets, dtype=float),
                self.targets,
                rtol=0.0,
                atol=1e-12,
            )
            and np.allclose(
                self.targets if next_targets is None else np.asarray(next_targets, dtype=float),
                self.next_targets,
                rtol=0.0,
                atol=1e-12,
            )
        )

    def try_install(
        self,
        executor: FiniteHorizonBackupExecutor,
        targets: Array,
        active_agents: Array,
        target_generation: int,
        next_targets: Array | None = None,
    ) -> bool:
        """Install only an on-time result for the unchanged route request."""

        return bool(
            self.handoff is not None
            and self.matches(
                targets,
                active_agents,
                target_generation,
                next_targets=next_targets,
            )
            and executor.try_install_handoff(self.handoff)
        )
