"""WP2 centralized hard-safety development model for multiple UAVs.

Learning is deliberately absent from WP2. Each UAV uses the frozen local LQI
controller and one centralized QP projects all acceleration commands onto
pairwise-separation and stationary-obstacle HOCBF constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from time import perf_counter
from typing import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, minimize

from .single_uav import (
    BandLimitedExplorer,
    LearningParams,
    Obstacle,
    UAVParams,
    learner_state,
    local_lqi_design,
    obstacle_barrier,
    physical_running_cost,
    project_action,
    rk4_step,
    uav_dynamics,
)
from .wp2_theory import (
    RobustSampledDataBounds,
    agent_sampled_data_acceleration_bounds,
    certify_pointwise_rate_feasibility,
    obstacle_sampled_data_margin,
    pairwise_sampled_data_margin,
    robust_h_psi1_lower_bounds,
    successor_robust_bounds,
    velocity_sampled_data_margin,
)
from .wp2_terminal import (
    MultiUAVHoverTerminalCertificate,
    certify_agent_hover_invariant,
    certify_hover_terminal_set,
    hover_terminal_backup_action,
    hover_terminal_measured_membership,
    terminal_anchor_separation_requirement,
)


Array = NDArray[np.float64]


@dataclass(frozen=True)
class MultiUAVNoise:
    """Independent bounded measurement and process disturbances."""

    position_measurement_bound: float = 0.0
    velocity_measurement_bound: float = 0.0
    process_acceleration_bound: float = 0.0

    def __post_init__(self) -> None:
        values = (
            self.position_measurement_bound,
            self.velocity_measurement_bound,
            self.process_acceleration_bound,
        )
        if any(not np.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("noise bounds must be finite and non-negative")


class RobustAdmissionError(ValueError):
    """Raised when the full RRS-HOCBF initial certificate rejects a run."""

    def __init__(self, reason: str, margin: float = np.nan) -> None:
        super().__init__(reason)
        self.reason = reason
        self.margin = float(margin)


@dataclass
class MultiUAVScenario:
    """Fixed multi-UAV task with optional per-agent waypoints."""

    name: str
    initial_positions: Array
    initial_velocities: Array
    goal_positions: Array
    waypoints: tuple[tuple[Array, ...], ...] = ()
    obstacles: tuple[Obstacle, ...] = ()
    start_delays: Array = field(default_factory=lambda: np.zeros(0))
    coordinated_cohorts: tuple[tuple[int, ...], ...] = ()
    vehicle_radius: float = 0.30
    separation_margin: float = 0.15
    waypoint_tolerance: float = 0.18
    coordinated_yield: bool = False
    yield_trigger_distance: float = 2.0
    yield_release_distance: float = 1.3

    def __post_init__(self) -> None:
        self.initial_positions = np.asarray(self.initial_positions, dtype=float).copy()
        self.initial_velocities = np.asarray(self.initial_velocities, dtype=float).copy()
        self.goal_positions = np.asarray(self.goal_positions, dtype=float).copy()
        if (
            self.initial_positions.ndim != 2
            or self.initial_positions.shape[1] != 3
            or self.initial_velocities.shape != self.initial_positions.shape
            or self.goal_positions.shape != self.initial_positions.shape
        ):
            raise ValueError("multi-UAV position, velocity, and goal arrays must be (N, 3)")
        if self.agent_count < 2:
            raise ValueError("a multi-UAV scenario requires at least two agents")
        if not all(
            np.all(np.isfinite(value))
            for value in (
                self.initial_positions,
                self.initial_velocities,
                self.goal_positions,
            )
        ):
            raise ValueError("scenario state arrays must be finite")
        if self.vehicle_radius <= 0.0 or self.separation_margin < 0.0:
            raise ValueError("vehicle radius must be positive and margin non-negative")
        if self.waypoint_tolerance <= 0.0:
            raise ValueError("waypoint tolerance must be positive")
        if self.coordinated_yield and self.agent_count != 2:
            raise ValueError("the current right-of-way coordinator supports two agents")
        if (
            self.yield_trigger_distance <= self.minimum_separation
            or self.yield_release_distance <= self.minimum_separation
            or self.yield_release_distance >= self.yield_trigger_distance
        ):
            raise ValueError("yield distances must exceed separation and release < trigger")
        if not self.waypoints:
            self.waypoints = tuple(() for _ in range(self.agent_count))
        if len(self.waypoints) != self.agent_count:
            raise ValueError("waypoints must contain one sequence per agent")
        converted: list[tuple[Array, ...]] = []
        for agent_waypoints in self.waypoints:
            sequence: list[Array] = []
            for waypoint in agent_waypoints:
                value = np.asarray(waypoint, dtype=float)
                if value.shape != (3,) or not np.all(np.isfinite(value)):
                    raise ValueError("every waypoint must be a finite length-three vector")
                sequence.append(value.copy())
            converted.append(tuple(sequence))
        self.waypoints = tuple(converted)
        self.obstacles = tuple(self.obstacles)
        delays = np.asarray(self.start_delays, dtype=float)
        if delays.size == 0:
            delays = np.zeros(self.agent_count)
        if (
            delays.shape != (self.agent_count,)
            or np.any(~np.isfinite(delays))
            or np.any(delays < 0.0)
        ):
            raise ValueError("start delays must be finite and non-negative with shape (N,)")
        self.start_delays = delays.copy()
        if self.coordinated_cohorts:
            converted_cohorts = tuple(
                tuple(int(agent) for agent in cohort)
                for cohort in self.coordinated_cohorts
            )
            flattened = [agent for cohort in converted_cohorts for agent in cohort]
            if (
                any(not cohort for cohort in converted_cohorts)
                or sorted(flattened) != list(range(self.agent_count))
            ):
                raise ValueError(
                    "coordinated cohorts must partition all scenario agents"
                )
            self.coordinated_cohorts = converted_cohorts
        if self.minimum_separation_h(self.initial_positions) < 0.0:
            raise ValueError("initial positions are outside the admissible pairwise safe set")
        for position in self.initial_positions:
            if any(obstacle_barrier(position, obstacle) < 0.0 for obstacle in self.obstacles):
                raise ValueError("an initial position is inside an obstacle safe boundary")

    @property
    def agent_count(self) -> int:
        return int(self.initial_positions.shape[0])

    @property
    def minimum_separation(self) -> float:
        return float(2.0 * self.vehicle_radius + self.separation_margin)

    def minimum_separation_h(self, positions: Array) -> float:
        values = [
            float(np.sum((positions[i] - positions[j]) ** 2) - self.minimum_separation**2)
            for i, j in combinations(range(self.agent_count), 2)
        ]
        return min(values)


@dataclass
class CentralSafetyDiagnostics:
    status: str = "not_run"
    solve_time_ms: float = 0.0
    intervention_norm_normalized: float = 0.0
    minimum_constraint_residual: float = np.nan
    fallback_used: bool = False
    deadline_missed: bool = False
    reason: str = ""
    pointwise_feasibility_margin: float = np.nan
    successor_feasibility_margin: float = np.nan
    certified_backup_used: bool = False
    circulation_active_agents: int = 0
    circulation_holding_agents: int = 0
    circulation_rejected_agents: int = 0


@dataclass(frozen=True)
class CoordinatedPlannerAttempt:
    """Persistent geometry and disposition for one coordinated plan attempt."""

    started_sample: int
    completed_sample: int
    cohort_index: int
    active_agents: tuple[int, ...]
    waypoint_indices: tuple[int, ...]
    source_step: int
    handoff_step: int
    source_horizon: int
    expansions: int
    outcome: str
    reason: str
    maximum_source_tube_radius: float
    minimum_source_pair_center_clearance: float
    minimum_source_obstacle_center_clearance: float
    source_certified_obstacle_clearance: float
    minimum_active_target_distance: float


@dataclass
class MultiUAVResult:
    states: Array
    measured_states: Array
    control_states: Array
    process_accelerations: Array
    targets: Array
    integral_errors: Array
    local_observations: Array
    waypoint_indices: NDArray[np.int64]
    actions_nominal: Array
    actions_applied: Array
    physical_costs: Array
    pairwise_barriers: Array
    obstacle_barriers: Array
    safety_intervention: Array
    safety_intervention_vectors: Array
    safety_solve_ms: Array
    safety_fallback: NDArray[np.bool_]
    safety_deadline_miss: NDArray[np.bool_]
    safety_constraint_residual: Array
    circulation_active_agents: NDArray[np.int64]
    circulation_holding_agents: NDArray[np.int64]
    circulation_rejected_agents: NDArray[np.int64]
    pointwise_feasibility_margin: Array
    successor_feasibility_margin: Array
    certified_backup_used: NDArray[np.bool_]
    terminal_backup_active: NDArray[np.bool_]
    backup_plan_available: NDArray[np.bool_]
    mission_action_admitted: NDArray[np.bool_]
    mission_action_plan_certified: NDArray[np.bool_]
    mission_action_planning_timeout: NDArray[np.bool_]
    backup_plan_shifted: NDArray[np.bool_]
    backup_plan_build_ms: Array
    backup_plan_horizon_steps: NDArray[np.int64]
    mission_candidate_plan_steps: NDArray[np.int64]
    mission_candidate_plan_reasons: tuple[str, ...]
    coordinated_yield: NDArray[np.bool_]
    coordinated_prefix_reused: NDArray[np.bool_]
    coordinated_cohort_index: NDArray[np.int64]
    coordinated_incremental_expansions: NDArray[np.int64]
    coordinated_incremental_handoff_installed: NDArray[np.bool_]
    coordinated_measurement_tube_reset_installed: NDArray[np.bool_]
    coordinated_measurement_tube_reset_ms: Array
    coordinated_startup_plan_ms: float
    coordinated_planner_attempts: tuple[CoordinatedPlannerAttempt, ...]
    initial_previous_actions: Array
    scenario: MultiUAVScenario
    params: tuple[UAVParams, ...]
    learning: LearningParams
    noise: MultiUAVNoise
    safety_distance_buffer: float
    velocity_filter_time_constant: float
    safety_memory_enabled: bool
    obstacle_context_enabled: bool
    compact_obstacle_context_enabled: bool
    safety_enabled: bool
    robust_sampled_data_bounds: RobustSampledDataBounds | None
    velocity_norm_bound: float | None
    robust_initial_admission: bool
    feasibility_reserve_fraction: float
    feasibility_reserve_cap: float
    successor_feasibility_enabled: bool
    terminal_hover_backup_enabled: bool
    finite_horizon_backup_enabled: bool
    coordinated_backup_enabled: bool
    coordinated_incremental_planner_enabled: bool
    coordinated_measurement_tube_reset_enabled: bool


@dataclass(frozen=True)
class RateAwareAdmissibilityResult:
    admitted: bool
    reason: str
    duration: float
    fallback_steps: int
    deadline_miss_steps: int
    true_violation_steps: int
    minimum_constraint_residual: float


def two_uav_crossing_scenario() -> MultiUAVScenario:
    """Perpendicular crossing designed to require active yielding."""

    return MultiUAVScenario(
        name="two_uav_perpendicular_crossing",
        initial_positions=np.array([[-2.2, 0.0, 1.5], [0.0, -2.0, 1.5]]),
        initial_velocities=np.zeros((2, 3)),
        goal_positions=np.array([[2.2, 0.0, 1.5], [0.0, 2.0, 1.5]]),
    )


def two_uav_symmetric_scenario() -> MultiUAVScenario:
    """Exact symmetric crossing; fixed QP priority supplies deterministic yielding."""

    return MultiUAVScenario(
        name="two_uav_symmetric_crossing",
        initial_positions=np.array([[-2.0, 0.0, 1.5], [0.0, -2.0, 1.5]]),
        initial_velocities=np.zeros((2, 3)),
        goal_positions=np.array([[2.0, 0.0, 1.5], [0.0, 2.0, 1.5]]),
        coordinated_yield=True,
    )


def two_uav_swap_scenario() -> MultiUAVScenario:
    """Position swap with explicit opposite-side waypoints to avoid deadlock."""

    return MultiUAVScenario(
        name="two_uav_waypoint_swap",
        initial_positions=np.array([[-2.2, 0.0, 1.5], [2.2, 0.0, 1.5]]),
        initial_velocities=np.zeros((2, 3)),
        goal_positions=np.array([[2.2, 0.0, 1.5], [-2.2, 0.0, 1.5]]),
        waypoints=(
            (np.array([0.0, 0.60, 1.5]),),
            (np.array([0.0, -0.60, 1.5]),),
        ),
    )


def two_uav_obstacle_scenario() -> MultiUAVScenario:
    """Two nearby lanes navigating around one stationary obstacle."""

    return MultiUAVScenario(
        name="two_uav_obstacle_lanes",
        initial_positions=np.array([[-2.2, -0.45, 1.5], [-2.2, 0.45, 1.5]]),
        initial_velocities=np.zeros((2, 3)),
        goal_positions=np.array([[2.2, -0.45, 1.5], [2.2, 0.45, 1.5]]),
        waypoints=(
            # Virtual switching points sit just inside the effective obstacle
            # radius. The 0.18 m switching tolerance changes to the final goal
            # outside the boundary; unfiltered inertia penetrates the boundary,
            # while the HOCBF supplies the required matched stress case.
            (np.array([0.0, -0.65, 1.5]),),
            (np.array([0.0, 0.65, 1.5]),),
        ),
        obstacles=(Obstacle(np.array([0.0, 0.0, 1.5]), 0.55, 0.15),),
    )


def two_uav_direct_obstacle_scenario() -> MultiUAVScenario:
    """Two independent direct-goal obstacle encounters without route hints."""

    return MultiUAVScenario(
        name="two_uav_direct_obstacle_lanes",
        initial_positions=np.array([[-2.5, -2.0, 1.5], [-2.5, 2.0, 1.5]]),
        initial_velocities=np.zeros((2, 3)),
        goal_positions=np.array([[2.5, -2.0, 1.5], [2.5, 2.0, 1.5]]),
        obstacles=(
            Obstacle(np.array([0.0, -2.0, 1.5]), radius=0.45, margin=0.20),
            Obstacle(np.array([0.0, 2.0, 1.5]), radius=0.45, margin=0.20),
        ),
    )


def terminal_admissible_two_uav_obstacle_case(
    *,
    bounds: RobustSampledDataBounds | None = None,
    terminal_construction_slack: float = 0.02,
) -> tuple[MultiUAVScenario, tuple[UAVParams, ...]]:
    """Build the fixed obstacle lanes with certificate-sized terminal spacing."""

    certificate_bounds = bounds or RobustSampledDataBounds()
    params = _default_multi_params(2)
    agents = tuple(
        certify_agent_hover_invariant(item, certificate_bounds) for item in params
    )
    required = terminal_anchor_separation_requirement(
        agents[0],
        agents[1],
        0.75,
        construction_slack=terminal_construction_slack,
    )
    lane_offset = max(0.45, 0.5 * required)
    scenario = MultiUAVScenario(
        name="terminal_admissible_two_uav_obstacle_lanes",
        initial_positions=np.array(
            [[-2.2, -lane_offset, 1.5], [-2.2, lane_offset, 1.5]]
        ),
        initial_velocities=np.zeros((2, 3)),
        goal_positions=np.array(
            [[2.2, -lane_offset, 1.5], [2.2, lane_offset, 1.5]]
        ),
        waypoints=(
            (np.array([0.0, -0.65, 1.5]),),
            (np.array([0.0, 0.65, 1.5]),),
        ),
        obstacles=(Obstacle(np.array([0.0, 0.0, 1.5]), 0.55, 0.15),),
    )
    terminal = certify_hover_terminal_set(scenario, params, certificate_bounds)
    if not terminal.admitted:
        raise RuntimeError(
            "fixed terminal-admissible obstacle construction failed: "
            + "; ".join(terminal.reasons)
        )
    if float(np.min(terminal.pairwise_clearance)) < terminal_construction_slack - 1e-10:
        raise RuntimeError("fixed obstacle terminal clearance is below its slack")
    return scenario, params


def two_uav_bottleneck_scenario() -> MultiUAVScenario:
    """Opposing passage through a one-lane gap with an explicit release schedule."""

    return MultiUAVScenario(
        name="two_uav_scheduled_bottleneck",
        initial_positions=np.array([[-2.4, 0.0, 1.5], [2.4, 1.25, 1.5]]),
        initial_velocities=np.zeros((2, 3)),
        goal_positions=np.array([[2.4, 0.0, 1.5], [-2.4, 0.0, 1.5]]),
        waypoints=(
            (np.array([0.0, 0.0, 1.5]),),
            (
                np.array([1.0, 1.25, 1.5]),
                np.array([1.0, 0.0, 1.5]),
                np.array([0.0, 0.0, 1.5]),
            ),
        ),
        obstacles=(
            Obstacle(np.array([0.0, -0.95, 1.5]), 0.45, 0.15),
            Obstacle(np.array([0.0, 0.95, 1.5]), 0.45, 0.15),
        ),
        start_delays=np.array([0.0, 3.0]),
        coordinated_yield=True,
    )


def _randomized_multi_params(
    rng: np.random.Generator, agent_count: int
) -> tuple[UAVParams, ...]:
    params: list[UAVParams] = []
    nominal = UAVParams()
    for _ in range(agent_count):
        params.append(
            UAVParams(
                nominal_drag=nominal.nominal_drag,
                actual_drag=nominal.nominal_drag * rng.uniform(0.75, 1.30, size=3),
                control_effectiveness=rng.uniform(0.82, 1.18, size=3),
                wind_acceleration=rng.uniform(-0.18, 0.18, size=3),
                acceleration_limit=nominal.acceleration_limit,
                acceleration_rate_limit=np.full(3, 12.0),
                speed_limit=nominal.speed_limit,
            )
        )
    return tuple(params)


def randomized_two_uav_crossing_case(
    seed: int,
) -> tuple[MultiUAVScenario, tuple[UAVParams, ...]]:
    """Randomize crossing orientation, arrival geometry, plant, and disturbance."""

    rng = np.random.default_rng(seed + 310_007)
    angle = float(rng.uniform(-np.pi, np.pi))
    first_axis = np.array([np.cos(angle), np.sin(angle), 0.0])
    second_axis = np.array([-np.sin(angle), np.cos(angle), 0.0])
    center = np.array(
        [rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), rng.uniform(1.3, 2.3)]
    )
    starts = rng.uniform(1.9, 2.35, size=2)
    goals = rng.uniform(1.9, 2.35, size=2)
    positions = np.vstack(
        [center - starts[0] * first_axis, center - starts[1] * second_axis]
    )
    goal_positions = np.vstack(
        [center + goals[0] * first_axis, center + goals[1] * second_axis]
    )
    velocities = rng.uniform(-0.08, 0.08, size=(2, 3))
    velocities[:, 2] *= 0.25
    scenario = MultiUAVScenario(
        name=f"randomized_two_uav_crossing_{seed}",
        initial_positions=positions,
        initial_velocities=velocities,
        goal_positions=goal_positions,
        vehicle_radius=float(rng.uniform(0.28, 0.32)),
        separation_margin=0.15,
        coordinated_yield=True,
    )
    return scenario, _randomized_multi_params(rng, 2)


def _obstacle_lateral_waypoint_offset(
    obstacle_center_radius: float,
    vehicle_radius: float,
    waypoint_advance: float,
    route_center_clearance: float,
) -> float:
    """Return a lateral component for an inflated-obstacle waypoint."""

    required_center_distance = (
        float(obstacle_center_radius)
        + float(vehicle_radius)
        + float(route_center_clearance)
    )
    if required_center_distance <= waypoint_advance:
        raise ValueError("required obstacle-route radius must exceed its advance")
    return float(
        np.sqrt(required_center_distance**2 - float(waypoint_advance) ** 2)
    )


def randomized_two_uav_obstacle_case(
    seed: int,
    *,
    route_center_clearance: float | None = 0.25,
) -> tuple[MultiUAVScenario, tuple[UAVParams, ...]]:
    """Randomize a two-lane matched obstacle stress case."""

    rng = np.random.default_rng(seed + 910_003)
    angle = float(rng.uniform(-np.pi, np.pi))
    direction = np.array([np.cos(angle), np.sin(angle), 0.0])
    normal = np.array([-np.sin(angle), np.cos(angle), 0.0])
    center = np.array(
        [rng.uniform(-0.20, 0.20), rng.uniform(-0.20, 0.20), rng.uniform(1.3, 2.3)]
    )
    effective_radius = float(rng.uniform(0.66, 0.74))
    lane_offset = effective_radius - float(rng.uniform(0.22, 0.27))
    legacy_waypoint_clearance = effective_radius + float(rng.uniform(0.05, 0.09))
    waypoint_advance = float(rng.uniform(0.40, 0.58))
    vehicle_radius = 0.30
    waypoint_clearance = (
        legacy_waypoint_clearance
        if route_center_clearance is None
        else _obstacle_lateral_waypoint_offset(
            effective_radius,
            vehicle_radius,
            waypoint_advance,
            route_center_clearance,
        )
    )
    start_distance = float(rng.uniform(2.0, 2.4))
    goal_distance = float(rng.uniform(2.0, 2.4))
    positions = np.vstack(
        [
            center - start_distance * direction - lane_offset * normal,
            center - start_distance * direction + lane_offset * normal,
        ]
    )
    goal_positions = np.vstack(
        [
            center + goal_distance * direction - lane_offset * normal,
            center + goal_distance * direction + lane_offset * normal,
        ]
    )
    velocities = rng.uniform(-0.06, 0.06, size=(2, 3))
    velocities[:, 2] *= 0.25
    scenario = MultiUAVScenario(
        name=f"randomized_two_uav_obstacle_{seed}",
        initial_positions=positions,
        initial_velocities=velocities,
        goal_positions=goal_positions,
        waypoints=(
            (
                center - waypoint_advance * direction - waypoint_clearance * normal,
                center + waypoint_advance * direction - waypoint_clearance * normal,
            ),
            (
                center - waypoint_advance * direction + waypoint_clearance * normal,
                center + waypoint_advance * direction + waypoint_clearance * normal,
            ),
        ),
        obstacles=(Obstacle(center, effective_radius - 0.15, 0.15),),
        vehicle_radius=vehicle_radius,
        separation_margin=0.15,
        waypoint_tolerance=0.18,
    )
    return scenario, _randomized_multi_params(rng, 2)


def randomized_two_uav_terminal_admissible_obstacle_case(
    seed: int,
    *,
    bounds: RobustSampledDataBounds | None = None,
    terminal_construction_slack: float = 0.02,
    route_center_clearance: float | None = 0.25,
) -> tuple[MultiUAVScenario, tuple[UAVParams, ...]]:
    """Construct a two-lane obstacle case with certified terminal spacing.

    This generator does not filter seeds. It first draws one bounded plant per
    UAV, certifies each agent's invariant hover radius, and then enlarges the
    symmetric terminal lanes enough to admit both tubes with fixed slack.
    """

    if not np.isfinite(terminal_construction_slack) or terminal_construction_slack < 0.0:
        raise ValueError("terminal construction slack must be finite and non-negative")
    certificate_bounds = bounds or RobustSampledDataBounds()
    rng = np.random.default_rng(seed + 3_910_079)
    angle = float(rng.uniform(-np.pi, np.pi))
    direction = np.array([np.cos(angle), np.sin(angle), 0.0])
    normal = np.array([-np.sin(angle), np.cos(angle), 0.0])
    center = np.array(
        [rng.uniform(-0.20, 0.20), rng.uniform(-0.20, 0.20), rng.uniform(1.3, 2.3)]
    )
    effective_radius = float(rng.uniform(0.66, 0.74))
    natural_lane_offset = effective_radius - float(rng.uniform(0.22, 0.27))
    legacy_waypoint_clearance = effective_radius + float(rng.uniform(0.05, 0.09))
    waypoint_advance = float(rng.uniform(0.40, 0.58))
    vehicle_radius = 0.30
    waypoint_clearance = (
        legacy_waypoint_clearance
        if route_center_clearance is None
        else _obstacle_lateral_waypoint_offset(
            effective_radius,
            vehicle_radius,
            waypoint_advance,
            route_center_clearance,
        )
    )
    start_distance = float(rng.uniform(2.0, 2.4))
    goal_distance = float(rng.uniform(2.0, 2.4))
    velocities = rng.uniform(-0.06, 0.06, size=(2, 3))
    velocities[:, 2] *= 0.25
    params = _randomized_multi_params(rng, 2)
    agent_certificates = tuple(
        certify_agent_hover_invariant(item, certificate_bounds) for item in params
    )
    minimum_separation = 0.75
    required_goal_distance = terminal_anchor_separation_requirement(
        agent_certificates[0],
        agent_certificates[1],
        minimum_separation,
        construction_slack=terminal_construction_slack,
    )
    lane_offset = max(natural_lane_offset, 0.5 * required_goal_distance)
    positions = np.vstack(
        [
            center - start_distance * direction - lane_offset * normal,
            center - start_distance * direction + lane_offset * normal,
        ]
    )
    goal_positions = np.vstack(
        [
            center + goal_distance * direction - lane_offset * normal,
            center + goal_distance * direction + lane_offset * normal,
        ]
    )
    scenario = MultiUAVScenario(
        name=f"randomized_two_uav_terminal_admissible_obstacle_{seed}",
        initial_positions=positions,
        initial_velocities=velocities,
        goal_positions=goal_positions,
        waypoints=(
            (
                center - waypoint_advance * direction - waypoint_clearance * normal,
                center + waypoint_advance * direction - waypoint_clearance * normal,
            ),
            (
                center - waypoint_advance * direction + waypoint_clearance * normal,
                center + waypoint_advance * direction + waypoint_clearance * normal,
            ),
        ),
        obstacles=(Obstacle(center, effective_radius - 0.15, 0.15),),
        vehicle_radius=vehicle_radius,
        separation_margin=0.15,
        waypoint_tolerance=0.18,
    )
    terminal = certify_hover_terminal_set(scenario, params, certificate_bounds)
    if not terminal.admitted:
        raise RuntimeError(
            "terminal-admissible construction failed: " + "; ".join(terminal.reasons)
        )
    if terminal.pairwise_clearance.size and float(np.min(terminal.pairwise_clearance)) < terminal_construction_slack - 1e-10:
        raise RuntimeError("constructed terminal pair clearance is below its declared slack")
    return scenario, params


def _four_way_geometry(
    center: Array,
    angle: float,
    start_distances: Array,
    goal_distances: Array,
    waypoint_offset: float,
    waypoint_advance: float = 0.0,
) -> tuple[Array, Array, tuple[tuple[Array, ...], ...]]:
    first_axis = np.array([np.cos(angle), np.sin(angle), 0.0])
    second_axis = np.array([-np.sin(angle), np.cos(angle), 0.0])
    directions = (first_axis, second_axis, -first_axis, -second_axis)
    lateral = (second_axis, -first_axis, -second_axis, first_axis)
    positions = np.vstack(
        [center - start_distances[index] * directions[index] for index in range(4)]
    )
    goals = np.vstack(
        [center + goal_distances[index] * directions[index] for index in range(4)]
    )
    if waypoint_advance > 0.0:
        waypoints = tuple(
            (
                center
                - waypoint_advance * directions[index]
                + waypoint_offset * lateral[index],
                center
                + waypoint_advance * directions[index]
                + waypoint_offset * lateral[index],
            )
            for index in range(4)
        )
    else:
        waypoints = tuple(
            (center + waypoint_offset * lateral[index],) for index in range(4)
        )
    return positions, goals, waypoints


def _four_way_obstacle_waypoint_offset(
    obstacle_center_radius: float,
    vehicle_radius: float,
    *,
    waypoint_advance: float = 0.50,
    route_center_clearance: float = 0.25,
) -> float:
    """Choose a lateral offset outside the vehicle-inflated obstacle.

    Each entry/exit waypoint is ``waypoint_advance`` metres before/after the
    obstacle centre along the route direction.  This construction therefore
    makes the waypoint's radial centre distance equal to the hypotenuse of
    the advance and lateral offset.  Solve for the lateral component instead
    of treating the obstacle radius as though the UAV were a point mass.
    """

    return _obstacle_lateral_waypoint_offset(
        obstacle_center_radius,
        vehicle_radius,
        waypoint_advance,
        route_center_clearance,
    )


def four_uav_intersection_scenario() -> MultiUAVScenario:
    """Four-way crossing with a distinct lateral route for every UAV."""

    center = np.array([0.0, 0.0, 1.5])
    positions, goals, waypoints = _four_way_geometry(
        center,
        0.0,
        np.full(4, 2.4),
        np.full(4, 2.4),
        0.65,
        waypoint_advance=0.50,
    )
    return MultiUAVScenario(
        name="four_uav_lateral_intersection",
        initial_positions=positions,
        initial_velocities=np.zeros((4, 3)),
        goal_positions=goals,
        waypoints=waypoints,
    )


def four_uav_obstacle_scenario(
    *,
    route_center_clearance: float | None = 0.25,
) -> MultiUAVScenario:
    """Four-way routing around one central stationary obstacle."""

    center = np.array([0.0, 0.0, 1.5])
    obstacle_center_radius = 0.45 + 0.15
    vehicle_radius = 0.30
    waypoint_advance = 0.50
    positions, goals, waypoints = _four_way_geometry(
        center,
        0.0,
        np.full(4, 2.4),
        np.full(4, 2.4),
        (
            0.62
            if route_center_clearance is None
            else _four_way_obstacle_waypoint_offset(
                obstacle_center_radius,
                vehicle_radius,
                waypoint_advance=waypoint_advance,
                route_center_clearance=route_center_clearance,
            )
        ),
        waypoint_advance=waypoint_advance,
    )
    return MultiUAVScenario(
        name="four_uav_central_obstacle",
        initial_positions=positions,
        initial_velocities=np.zeros((4, 3)),
        goal_positions=goals,
        waypoints=waypoints,
        obstacles=(Obstacle(center, 0.45, 0.15),),
        vehicle_radius=vehicle_radius,
    )


def four_uav_dense_start_scenario() -> MultiUAVScenario:
    """Dense cyclic exchange with 1.0 m initial neighbor spacing."""

    positions = np.array(
        [
            [-0.5, -0.5, 1.5],
            [-0.5, 0.5, 1.5],
            [0.5, 0.5, 1.5],
            [0.5, -0.5, 1.5],
        ]
    )
    goals = positions[[2, 3, 0, 1]].copy()
    offset = 1.00
    waypoints = (
        (
            np.array([-offset, offset, 1.5]),
            np.array([offset, offset, 1.5]),
        ),
        (
            np.array([offset, offset, 1.5]),
            np.array([offset, -offset, 1.5]),
        ),
        (
            np.array([offset, -offset, 1.5]),
            np.array([-offset, -offset, 1.5]),
        ),
        (
            np.array([-offset, -offset, 1.5]),
            np.array([-offset, offset, 1.5]),
        ),
    )
    return MultiUAVScenario(
        name="four_uav_dense_cyclic_exchange",
        initial_positions=positions,
        initial_velocities=np.zeros((4, 3)),
        goal_positions=goals,
        waypoints=waypoints,
    )


def terminal_admissible_four_uav_dense_start_case(
    *,
    bounds: RobustSampledDataBounds | None = None,
    terminal_construction_slack: float = 0.02,
) -> tuple[MultiUAVScenario, tuple[UAVParams, ...]]:
    """Build the fixed dense exchange with robustly separated goal tubes."""

    certificate_bounds = bounds or RobustSampledDataBounds()
    params = _default_multi_params(4)
    agents = tuple(
        certify_agent_hover_invariant(item, certificate_bounds) for item in params
    )
    required_side = max(
        terminal_anchor_separation_requirement(
            agents[first],
            agents[second],
            0.75,
            construction_slack=terminal_construction_slack,
        )
        for first in range(4)
        for second in range(first + 1, 4)
    )
    half_width = max(0.5, 0.5 * required_side)
    positions = np.array(
        [
            [-half_width, -half_width, 1.5],
            [-half_width, half_width, 1.5],
            [half_width, half_width, 1.5],
            [half_width, -half_width, 1.5],
        ]
    )
    goals = positions[[2, 3, 0, 1]].copy()
    waypoint_offset = max(1.00, half_width + 0.50)
    waypoints = (
        (
            np.array([-waypoint_offset, waypoint_offset, 1.5]),
            np.array([waypoint_offset, waypoint_offset, 1.5]),
        ),
        (
            np.array([waypoint_offset, waypoint_offset, 1.5]),
            np.array([waypoint_offset, -waypoint_offset, 1.5]),
        ),
        (
            np.array([waypoint_offset, -waypoint_offset, 1.5]),
            np.array([-waypoint_offset, -waypoint_offset, 1.5]),
        ),
        (
            np.array([-waypoint_offset, -waypoint_offset, 1.5]),
            np.array([-waypoint_offset, waypoint_offset, 1.5]),
        ),
    )
    scenario = MultiUAVScenario(
        name="terminal_admissible_four_uav_dense_cyclic_exchange",
        initial_positions=positions,
        initial_velocities=np.zeros((4, 3)),
        goal_positions=goals,
        waypoints=waypoints,
        coordinated_cohorts=((0, 1, 2, 3),),
    )
    terminal = certify_hover_terminal_set(scenario, params, certificate_bounds)
    if not terminal.admitted:
        raise RuntimeError(
            "fixed terminal-admissible dense construction failed: "
            + "; ".join(terminal.reasons)
        )
    if float(np.min(terminal.pairwise_clearance)) < terminal_construction_slack - 1e-10:
        raise RuntimeError("fixed dense terminal clearance is below its slack")
    return scenario, params


def randomized_four_uav_intersection_case(
    seed: int,
) -> tuple[MultiUAVScenario, tuple[UAVParams, ...]]:
    """Randomize a four-way pairwise-interaction development case."""

    rng = np.random.default_rng(seed + 1_410_011)
    center = np.array(
        [rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(1.3, 2.3)]
    )
    positions, goals, waypoints = _four_way_geometry(
        center,
        float(rng.uniform(-np.pi, np.pi)),
        rng.uniform(2.2, 2.6, size=4),
        rng.uniform(2.2, 2.6, size=4),
        float(rng.uniform(0.65, 0.75)),
        waypoint_advance=0.50,
    )
    velocities = rng.uniform(-0.05, 0.05, size=(4, 3))
    velocities[:, 2] *= 0.25
    scenario = MultiUAVScenario(
        name=f"randomized_four_uav_intersection_{seed}",
        initial_positions=positions,
        initial_velocities=velocities,
        goal_positions=goals,
        waypoints=waypoints,
        vehicle_radius=float(rng.uniform(0.28, 0.31)),
        separation_margin=0.15,
    )
    return scenario, _randomized_multi_params(rng, 4)


def randomized_four_uav_obstacle_case(
    seed: int,
    *,
    route_center_clearance: float | None = 0.25,
) -> tuple[MultiUAVScenario, tuple[UAVParams, ...]]:
    """Randomize four-UAV routing around one central obstacle."""

    rng = np.random.default_rng(seed + 1_910_021)
    center = np.array(
        [rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(1.3, 2.3)]
    )
    effective_radius = float(rng.uniform(0.56, 0.62))
    angle = float(rng.uniform(-np.pi, np.pi))
    start_distances = rng.uniform(2.2, 2.6, size=4)
    goal_distances = rng.uniform(2.2, 2.6, size=4)
    legacy_waypoint_clearance = float(rng.uniform(0.02, 0.07))
    vehicle_radius = 0.30
    waypoint_advance = 0.50
    waypoint_offset = (
        effective_radius + legacy_waypoint_clearance
        if route_center_clearance is None
        else _four_way_obstacle_waypoint_offset(
            effective_radius,
            vehicle_radius,
            waypoint_advance=waypoint_advance,
            route_center_clearance=route_center_clearance,
        )
    )
    positions, goals, waypoints = _four_way_geometry(
        center,
        angle,
        start_distances,
        goal_distances,
        waypoint_offset,
        waypoint_advance=waypoint_advance,
    )
    velocities = rng.uniform(-0.05, 0.05, size=(4, 3))
    velocities[:, 2] *= 0.25
    scenario = MultiUAVScenario(
        name=f"randomized_four_uav_obstacle_{seed}",
        initial_positions=positions,
        initial_velocities=velocities,
        goal_positions=goals,
        waypoints=waypoints,
        obstacles=(Obstacle(center, effective_radius - 0.15, 0.15),),
        vehicle_radius=vehicle_radius,
        separation_margin=0.15,
    )
    return scenario, _randomized_multi_params(rng, 4)


def randomized_two_uav_rrs_obstacle_case(
    seed: int,
) -> tuple[MultiUAVScenario, tuple[UAVParams, ...]]:
    """RRS obstacle route whose final lane goals have robust separation slack."""

    rng = np.random.default_rng(seed + 910_003)
    angle = float(rng.uniform(-np.pi, np.pi))
    direction = np.array([np.cos(angle), np.sin(angle), 0.0])
    normal = np.array([-np.sin(angle), np.cos(angle), 0.0])
    center = np.array(
        [rng.uniform(-0.20, 0.20), rng.uniform(-0.20, 0.20), rng.uniform(1.3, 2.3)]
    )
    effective_radius = float(rng.uniform(0.66, 0.74))
    lane_offset = effective_radius - float(rng.uniform(0.12, 0.16))
    waypoint_clearance = effective_radius + float(rng.uniform(0.05, 0.09))
    waypoint_advance = float(rng.uniform(0.40, 0.58))
    start_distance = float(rng.uniform(2.0, 2.4))
    goal_distance = float(rng.uniform(2.0, 2.4))
    positions = np.vstack(
        [
            center - start_distance * direction - lane_offset * normal,
            center - start_distance * direction + lane_offset * normal,
        ]
    )
    goal_positions = np.vstack(
        [
            center + goal_distance * direction - lane_offset * normal,
            center + goal_distance * direction + lane_offset * normal,
        ]
    )
    velocities = rng.uniform(-0.06, 0.06, size=(2, 3))
    velocities[:, 2] *= 0.25
    scenario = MultiUAVScenario(
        name=f"randomized_two_uav_rrs_obstacle_{seed}",
        initial_positions=positions,
        initial_velocities=velocities,
        goal_positions=goal_positions,
        waypoints=(
            (
                center - waypoint_advance * direction - waypoint_clearance * normal,
                center + waypoint_advance * direction - waypoint_clearance * normal,
            ),
            (
                center - waypoint_advance * direction + waypoint_clearance * normal,
                center + waypoint_advance * direction + waypoint_clearance * normal,
            ),
        ),
        obstacles=(Obstacle(center, effective_radius - 0.15, 0.15),),
        vehicle_radius=0.30,
        separation_margin=0.15,
        waypoint_tolerance=0.18,
    )
    return scenario, _randomized_multi_params(rng, 2)


def randomized_four_uav_rrs_intersection_case(
    seed: int,
) -> tuple[MultiUAVScenario, tuple[UAVParams, ...]]:
    """RRS four-way route with a jointly admissible waypoint ring."""

    rng = np.random.default_rng(seed + 1_410_011)
    center = np.array(
        [rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(1.3, 2.3)]
    )
    positions, goals, waypoints = _four_way_geometry(
        center,
        float(rng.uniform(-np.pi, np.pi)),
        rng.uniform(2.2, 2.6, size=4),
        rng.uniform(2.2, 2.6, size=4),
        float(rng.uniform(0.65, 0.75)),
        waypoint_advance=0.50,
    )
    velocities = rng.uniform(-0.05, 0.05, size=(4, 3))
    velocities[:, 2] *= 0.25
    scenario = MultiUAVScenario(
        name=f"randomized_four_uav_rrs_intersection_{seed}",
        initial_positions=positions,
        initial_velocities=velocities,
        goal_positions=goals,
        waypoints=waypoints,
        vehicle_radius=float(rng.uniform(0.28, 0.31)),
        separation_margin=0.15,
    )
    return scenario, _randomized_multi_params(rng, 4)


def randomized_radial_uav_case(
    seed: int, agent_count: int, *, with_obstacle: bool
) -> tuple[MultiUAVScenario, tuple[UAVParams, ...]]:
    """Generate a routed radial exchange for six/eight-UAV development tests."""

    if agent_count not in (6, 8):
        raise ValueError("radial development cases are defined for 6 or 8 UAVs")
    rng = np.random.default_rng(
        seed + 2_410_033 + 100_003 * agent_count + (50_021 if with_obstacle else 0)
    )
    center = np.array(
        [rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(1.4, 2.1)]
    )
    base_angle = float(rng.uniform(-np.pi, np.pi))
    angles = base_angle + 2.0 * np.pi * np.arange(agent_count) / agent_count
    directions = np.column_stack(
        [np.cos(angles), np.sin(angles), np.zeros(agent_count)]
    )
    laterals = np.column_stack(
        [-np.sin(angles), np.cos(angles), np.zeros(agent_count)]
    )
    starts = rng.uniform(2.5, 2.9, size=agent_count)
    goals = rng.uniform(2.5, 2.9, size=agent_count)
    positions = center - starts[:, None] * directions
    goal_positions = center + goals[:, None] * directions
    minimum_separation = 0.75
    routed_radius = max(
        1.4,
        minimum_separation / np.sin(np.pi / agent_count),
    )
    obstacle: tuple[Obstacle, ...] = ()
    if with_obstacle:
        effective_radius = float(rng.uniform(0.60, 0.68))
        routed_radius = max(routed_radius, effective_radius + 0.32)
        obstacle = (Obstacle(center, effective_radius - 0.15, 0.15),)
    waypoint_advance = 0.50
    waypoints = tuple(
        (
            center
            - waypoint_advance * directions[index]
            + routed_radius * laterals[index],
            center
            + waypoint_advance * directions[index]
            + routed_radius * laterals[index],
            center
            + routed_radius * directions[index]
            + waypoint_advance * laterals[index],
        )
        for index in range(agent_count)
    )
    velocities = rng.uniform(-0.04, 0.04, size=(agent_count, 3))
    velocities[:, 2] *= 0.25
    label = "obstacle" if with_obstacle else "intersection"
    scenario = MultiUAVScenario(
        name=f"randomized_{agent_count}_uav_radial_{label}_{seed}",
        initial_positions=positions,
        initial_velocities=velocities,
        goal_positions=goal_positions,
        waypoints=waypoints,
        obstacles=obstacle,
        start_delays=18.0 * (
            np.arange(agent_count, dtype=float) % (agent_count // 2)
        ),
        vehicle_radius=0.30,
        separation_margin=0.15,
        coordinated_cohorts=(tuple(range(agent_count)),),
    )
    return scenario, _randomized_multi_params(rng, agent_count)


def randomized_two_uav_rate_stress_case(
    seed: int,
) -> tuple[MultiUAVScenario, tuple[UAVParams, ...], Array]:
    """Physical-HOCBF-admissible state with an adversarial previous command."""

    rng = np.random.default_rng(seed + 2_910_047)
    angle = float(rng.uniform(-np.pi, np.pi))
    direction = np.array([np.cos(angle), np.sin(angle), 0.0])
    normal = np.array([-np.sin(angle), np.cos(angle), 0.0])
    center = np.array(
        [rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(1.4, 2.1)]
    )
    distance = float(rng.uniform(1.02, 1.14))
    minimum_separation = 0.75
    h_value = distance**2 - minimum_separation**2
    inward_speed = 0.65 * h_value / (2.0 * distance)
    positions = np.vstack(
        [center - 0.5 * distance * direction, center + 0.5 * distance * direction]
    )
    velocities = np.vstack([inward_speed * direction, -inward_speed * direction])
    scenario = MultiUAVScenario(
        name=f"randomized_two_uav_rate_stress_{seed}",
        initial_positions=positions,
        initial_velocities=velocities,
        goal_positions=np.vstack(
            [center + 2.0 * direction, center - 2.0 * direction]
        ),
        waypoints=(
            (center + 0.75 * normal,),
            (center - 0.75 * normal,),
        ),
    )
    params = _randomized_multi_params(rng, 2)
    previous_actions = np.vstack([3.0 * direction, -3.0 * direction])
    return scenario, params, previous_actions


def randomized_two_uav_uncertainty_stress_case(
    seed: int,
) -> tuple[MultiUAVScenario, tuple[UAVParams, ...]]:
    """Near-boundary crossing for prescribed worst-direction bounded errors."""

    rng = np.random.default_rng(seed + 3_410_057)
    # Fix the direction to the x axis so the prescribed worst-direction error
    # profile is identical across seeds; center and clearance remain randomized.
    direction = np.array([1.0, 0.0, 0.0])
    center = np.array(
        [rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), rng.uniform(1.4, 2.1)]
    )
    distance = float(rng.uniform(0.80, 0.90))
    scenario = MultiUAVScenario(
        name=f"randomized_two_uav_uncertainty_stress_{seed}",
        initial_positions=np.vstack(
            [center - 0.5 * distance * direction, center + 0.5 * distance * direction]
        ),
        initial_velocities=np.zeros((2, 3)),
        goal_positions=np.vstack(
            [center + 2.0 * direction, center - 2.0 * direction]
        ),
    )
    # Keep the plant fixed here: this family isolates bounded sensing/process
    # error rather than conflating it with the separate plant-randomization audit.
    return scenario, _default_multi_params(2)


def coordinated_route_cohorts(
    scenario: MultiUAVScenario,
) -> tuple[tuple[int, ...], ...]:
    """Return fixed mutual-exchange cohorts in deterministic priority order."""

    if scenario.coordinated_cohorts:
        return scenario.coordinated_cohorts
    count = scenario.agent_count
    distances = np.linalg.norm(
        scenario.goal_positions[:, None, :]
        - scenario.initial_positions[None, :, :],
        axis=2,
    )
    nearest = np.argmin(distances, axis=1)
    assigned: set[int] = set()
    cohorts: list[tuple[int, ...]] = []
    priority = sorted(
        range(count), key=lambda item: (scenario.start_delays[item], item)
    )
    for agent in priority:
        if agent in assigned:
            continue
        partner = int(nearest[agent])
        if (
            partner != agent
            and partner not in assigned
            and int(nearest[partner]) == agent
            and distances[agent, partner] <= scenario.minimum_separation
            and distances[partner, agent] <= scenario.minimum_separation
        ):
            cohort = tuple(sorted((agent, partner)))
        else:
            cohort = (agent,)
        cohorts.append(cohort)
        assigned.update(cohort)
    return tuple(cohorts)


def _coordinated_attempt_record(
    plan,
    *,
    started_sample: int,
    completed_sample: int,
    cohort_index: int,
    active_agents: Array,
    waypoint_indices: Array,
    source_step: int,
    handoff_step: int,
    expansions: int,
    outcome: str,
    reason: str,
    targets: Array,
    scenario: MultiUAVScenario,
) -> CoordinatedPlannerAttempt:
    """Snapshot enough geometry to diagnose an attempt without rerunning it."""

    center = plan.center_states[source_step]
    active = np.flatnonzero(np.asarray(active_agents, dtype=bool))
    pair_clearance = min(
        (
            float(np.linalg.norm(center[first, :3] - center[second, :3]))
            - scenario.minimum_separation
            for first, second in combinations(range(scenario.agent_count), 2)
        ),
        default=np.inf,
    )
    obstacle_clearance = min(
        (
            float(np.linalg.norm(center[agent, :3] - obstacle.center))
            - obstacle.effective_radius
            for agent in range(scenario.agent_count)
            for obstacle in scenario.obstacles
        ),
        default=np.inf,
    )
    target_distance = min(
        (
            float(np.linalg.norm(center[agent, :3] - targets[agent]))
            for agent in active
        ),
        default=np.inf,
    )
    return CoordinatedPlannerAttempt(
        started_sample=int(started_sample),
        completed_sample=int(completed_sample),
        cohort_index=int(cohort_index),
        active_agents=tuple(int(item) for item in active),
        waypoint_indices=tuple(int(item) for item in waypoint_indices),
        source_step=int(source_step),
        handoff_step=int(handoff_step),
        source_horizon=int(plan.horizon_steps),
        expansions=int(expansions),
        outcome=str(outcome),
        reason=str(reason),
        maximum_source_tube_radius=float(
            np.max(plan.tube_p_radii[source_step])
        ),
        minimum_source_pair_center_clearance=float(pair_clearance),
        minimum_source_obstacle_center_clearance=float(obstacle_clearance),
        source_certified_obstacle_clearance=float(
            plan.minimum_obstacle_clearance
        ),
        minimum_active_target_distance=float(target_distance),
    )


class CentralizedHOCBFFilter:
    """Centralized acceleration projection with hard linear HOCBF rows."""

    def __init__(
        self,
        params: Sequence[UAVParams],
        learning: LearningParams,
        scenario: MultiUAVScenario,
        priority_weights: Array | None = None,
        safety_distance_buffer: float = 0.0,
        robust_sampled_data_bounds: RobustSampledDataBounds | None = None,
        velocity_norm_bound: float | None = None,
        feasibility_reserve_fraction: float = 0.0,
        feasibility_reserve_cap: float = np.inf,
    ) -> None:
        self.params = tuple(params)
        self.learning = learning
        self.scenario = scenario
        if not np.isfinite(safety_distance_buffer) or safety_distance_buffer < 0.0:
            raise ValueError("safety distance buffer must be finite and non-negative")
        self.safety_distance_buffer = float(safety_distance_buffer)
        self.robust_sampled_data_bounds = robust_sampled_data_bounds
        if robust_sampled_data_bounds is not None:
            if velocity_norm_bound is not None and not np.isclose(
                velocity_norm_bound, robust_sampled_data_bounds.velocity_norm_bound
            ):
                raise ValueError("velocity bounds disagree")
            velocity_norm_bound = robust_sampled_data_bounds.velocity_norm_bound
        if velocity_norm_bound is not None and (
            not np.isfinite(velocity_norm_bound) or velocity_norm_bound <= 0.0
        ):
            raise ValueError("velocity norm bound must be finite and positive")
        self.velocity_norm_bound = velocity_norm_bound
        if (
            not np.isfinite(feasibility_reserve_fraction)
            or feasibility_reserve_fraction < 0.0
            or feasibility_reserve_fraction >= 1.0
        ):
            raise ValueError("feasibility reserve fraction must lie in [0,1)")
        self.feasibility_reserve_fraction = float(feasibility_reserve_fraction)
        if feasibility_reserve_cap <= 0.0 or np.isnan(feasibility_reserve_cap):
            raise ValueError("feasibility reserve cap must be positive")
        self.feasibility_reserve_cap = float(feasibility_reserve_cap)
        if len(self.params) != scenario.agent_count:
            raise ValueError("one UAV parameter set is required per agent")
        if priority_weights is None:
            # Fixed right-of-way breaks symmetric yielding without weakening a
            # hard constraint: lower-index agents are costlier to modify.
            priority_weights = np.linspace(1.5, 1.0, scenario.agent_count)
        self.priority_weights = np.asarray(priority_weights, dtype=float)
        if self.priority_weights.shape != (scenario.agent_count,) or np.any(
            self.priority_weights <= 0.0
        ):
            raise ValueError("priority weights must be positive with shape (N,)")
        self.pairs = tuple(combinations(range(scenario.agent_count), 2))

    def extended_safe_set_values(self, states: Array) -> tuple[Array, Array]:
        """Return relative-degree-two initial-set values psi_1 = h_dot + alpha*h."""

        positions = states[:, :3]
        velocities = states[:, 3:]
        alpha = self.learning.hocbf_alpha_1
        pair_values: list[float] = []
        obstacle_values: list[float] = []
        for first, second in self.pairs:
            displacement = positions[first] - positions[second]
            relative_velocity = velocities[first] - velocities[second]
            h = float(
                displacement @ displacement
                - (self.scenario.minimum_separation + self.safety_distance_buffer) ** 2
            )
            h_dot = 2.0 * float(displacement @ relative_velocity)
            pair_values.append(h_dot + alpha * h)
        for agent in range(self.scenario.agent_count):
            for obstacle in self.scenario.obstacles:
                displacement = positions[agent] - obstacle.center
                h = float(
                    displacement @ displacement
                    - (obstacle.effective_radius + self.safety_distance_buffer) ** 2
                )
                h_dot = 2.0 * float(displacement @ velocities[agent])
                obstacle_values.append(h_dot + alpha * h)
        return np.asarray(pair_values), np.asarray(obstacle_values)

    def robust_initial_set_lower_bounds(
        self, measured_states: Array
    ) -> tuple[Array, Array, Array]:
        """Certify the initial HOCBF and velocity domains from bounded measurements."""

        if self.robust_sampled_data_bounds is None:
            raise ValueError("robust sampled-data bounds are required")
        states = np.asarray(measured_states, dtype=float)
        if states.shape != (self.scenario.agent_count, 6):
            raise ValueError("measured states must have shape (N,6)")
        bounds = self.robust_sampled_data_bounds
        alpha = self.learning.hocbf_alpha_1
        pair_error_p = 2.0 * np.sqrt(3.0) * bounds.position_error_inf
        pair_error_v = 2.0 * np.sqrt(3.0) * bounds.velocity_error_inf
        obstacle_error_p = np.sqrt(3.0) * bounds.position_error_inf
        obstacle_error_v = np.sqrt(3.0) * bounds.velocity_error_inf
        barrier_lower: list[float] = []
        psi_lower: list[float] = []
        for first, second in self.pairs:
            h_value, psi_value = robust_h_psi1_lower_bounds(
                states[first, :3] - states[second, :3],
                states[first, 3:] - states[second, 3:],
                self.scenario.minimum_separation + self.safety_distance_buffer,
                pair_error_p,
                pair_error_v,
                alpha_1=alpha,
            )
            barrier_lower.append(h_value)
            psi_lower.append(psi_value)
        for agent in range(self.scenario.agent_count):
            for obstacle in self.scenario.obstacles:
                h_value, psi_value = robust_h_psi1_lower_bounds(
                    states[agent, :3] - obstacle.center,
                    states[agent, 3:],
                    obstacle.effective_radius + self.safety_distance_buffer,
                    obstacle_error_p,
                    obstacle_error_v,
                    alpha_1=alpha,
                )
                barrier_lower.append(h_value)
                psi_lower.append(psi_value)
        component_limit = bounds.velocity_norm_bound / np.sqrt(3.0)
        velocity_lower = component_limit - (
            np.abs(states[:, 3:]) + bounds.velocity_error_inf
        )
        return (
            np.asarray(barrier_lower, dtype=float),
            np.asarray(psi_lower, dtype=float),
            velocity_lower,
        )

    def barrier_values(
        self, states: Array, *, buffered: bool
    ) -> tuple[Array, Array]:
        """Evaluate pairwise and obstacle barriers on the supplied states."""

        buffer = self.safety_distance_buffer if buffered else 0.0
        positions = np.asarray(states, dtype=float)[:, :3]
        pairwise = np.asarray(
            [
                float(
                    np.sum((positions[first] - positions[second]) ** 2)
                    - (self.scenario.minimum_separation + buffer) ** 2
                )
                for first, second in self.pairs
            ]
        )
        obstacle_values = np.asarray(
            [
                float(
                    np.sum((positions[agent] - obstacle.center) ** 2)
                    - (obstacle.effective_radius + buffer) ** 2
                )
                for agent in range(self.scenario.agent_count)
                for obstacle in self.scenario.obstacles
            ]
        )
        return pairwise, obstacle_values

    def _dynamic_bounds(self, previous_actions: Array) -> tuple[Array, Array]:
        lower: list[Array] = []
        upper: list[Array] = []
        for index, params in enumerate(self.params):
            delta = params.acceleration_rate_limit * self.learning.dt
            lower.append(
                np.maximum(-params.acceleration_limit, previous_actions[index] - delta)
            )
            upper.append(
                np.minimum(params.acceleration_limit, previous_actions[index] + delta)
            )
        return np.concatenate(lower), np.concatenate(upper)

    def constraints(
        self, states: Array, previous_actions: Array | None = None
    ) -> tuple[Array, Array, Array, Array]:
        count = self.scenario.agent_count
        alpha_1 = self.learning.hocbf_alpha_1
        alpha_2 = self.learning.hocbf_alpha_2
        rows: list[Array] = []
        bounds: list[float] = []
        pairwise_h: list[float] = []
        obstacle_h: list[float] = []
        positions = states[:, :3]
        velocities = states[:, 3:]
        if self.robust_sampled_data_bounds is not None:
            if previous_actions is None:
                raise ValueError(
                    "previous actions are required for rate-aware sampled-data margins"
                )
            previous_actions = np.asarray(previous_actions, dtype=float)
            if previous_actions.shape != (count, 3):
                raise ValueError("previous actions must have shape (N,3)")
        drifts = np.vstack(
            [
                -params.actual_drag * velocities[index] + params.wind_acceleration
                for index, params in enumerate(self.params)
            ]
        )
        cached_acceleration_bounds: list[tuple[float, float]] | None = None
        if self.robust_sampled_data_bounds is not None:
            cached_acceleration_bounds = [
                agent_sampled_data_acceleration_bounds(
                    self.params[index],
                    velocities[index],
                    previous_actions[index],
                    self.robust_sampled_data_bounds,
                )
                for index in range(count)
            ]

        for first, second in self.pairs:
            displacement = positions[first] - positions[second]
            relative_velocity = velocities[first] - velocities[second]
            h = float(
                displacement @ displacement
                - (self.scenario.minimum_separation + self.safety_distance_buffer) ** 2
            )
            h_dot = 2.0 * float(displacement @ relative_velocity)
            uncontrolled = (
                2.0 * float(relative_velocity @ relative_velocity)
                + 2.0 * float(displacement @ (drifts[first] - drifts[second]))
                + (alpha_1 + alpha_2) * h_dot
                + alpha_1 * alpha_2 * h
            )
            row = np.zeros(3 * count)
            row[3 * first : 3 * first + 3] = (
                2.0 * displacement * self.params[first].control_effectiveness
            )
            row[3 * second : 3 * second + 3] = (
                -2.0 * displacement * self.params[second].control_effectiveness
            )
            rows.append(row)
            robust_margin = self.learning.hocbf_robust_margin
            if self.robust_sampled_data_bounds is not None:
                robust_margin = pairwise_sampled_data_margin(
                    displacement,
                    relative_velocity,
                    self.params[first],
                    self.params[second],
                    self.robust_sampled_data_bounds,
                    alpha_1=alpha_1,
                    alpha_2=alpha_2,
                    previous_actions=(
                        previous_actions[first],
                        previous_actions[second],
                    ),
                    measured_agent_velocities=(
                        velocities[first],
                        velocities[second],
                    ),
                    acceleration_bounds=(
                        cached_acceleration_bounds[first],
                        cached_acceleration_bounds[second],
                    ),
                ).total
            bounds.append(robust_margin - uncontrolled)
            pairwise_h.append(h)

        for agent in range(count):
            position = positions[agent]
            velocity = velocities[agent]
            for obstacle in self.scenario.obstacles:
                displacement = position - obstacle.center
                h = float(
                    displacement @ displacement
                    - (obstacle.effective_radius + self.safety_distance_buffer) ** 2
                )
                h_dot = 2.0 * float(displacement @ velocity)
                uncontrolled = (
                    2.0 * float(velocity @ velocity)
                    + 2.0 * float(displacement @ drifts[agent])
                    + (alpha_1 + alpha_2) * h_dot
                    + alpha_1 * alpha_2 * h
                )
                row = np.zeros(3 * count)
                row[3 * agent : 3 * agent + 3] = (
                    2.0 * displacement * self.params[agent].control_effectiveness
                )
                rows.append(row)
                robust_margin = self.learning.hocbf_robust_margin
                if self.robust_sampled_data_bounds is not None:
                    robust_margin = obstacle_sampled_data_margin(
                        displacement,
                        velocity,
                        self.params[agent],
                        self.robust_sampled_data_bounds,
                        alpha_1=alpha_1,
                        alpha_2=alpha_2,
                        previous_action=previous_actions[agent],
                        measured_agent_velocity=velocity,
                        acceleration_bounds=cached_acceleration_bounds[agent],
                    ).total
                bounds.append(robust_margin - uncontrolled)
                obstacle_h.append(h)

        if self.velocity_norm_bound is not None:
            component_limit = self.velocity_norm_bound / np.sqrt(3.0)
            for agent in range(count):
                velocity = velocities[agent]
                margins = np.zeros(3)
                if self.robust_sampled_data_bounds is not None:
                    margins = velocity_sampled_data_margin(
                        self.params[agent],
                        velocity,
                        previous_actions[agent],
                        self.robust_sampled_data_bounds,
                        alpha=alpha_1,
                        true_acceleration_bound=cached_acceleration_bounds[agent][1],
                    )
                for axis in range(3):
                    upper_row = np.zeros(3 * count)
                    upper_row[3 * agent + axis] = -self.params[
                        agent
                    ].control_effectiveness[axis]
                    upper_uncontrolled = (
                        self.params[agent].actual_drag[axis] * velocity[axis]
                        - self.params[agent].wind_acceleration[axis]
                        + alpha_1 * (component_limit - velocity[axis])
                    )
                    rows.append(upper_row)
                    bounds.append(float(margins[axis] - upper_uncontrolled))

                    lower_row = np.zeros(3 * count)
                    lower_row[3 * agent + axis] = self.params[
                        agent
                    ].control_effectiveness[axis]
                    lower_uncontrolled = (
                        -self.params[agent].actual_drag[axis] * velocity[axis]
                        + self.params[agent].wind_acceleration[axis]
                        + alpha_1 * (component_limit + velocity[axis])
                    )
                    rows.append(lower_row)
                    bounds.append(float(margins[axis] - lower_uncontrolled))

        matrix = np.vstack(rows) if rows else np.zeros((0, 3 * count))
        return (
            matrix,
            np.asarray(bounds, dtype=float),
            np.asarray(pairwise_h, dtype=float),
            np.asarray(obstacle_h, dtype=float),
        )

    def _emergency_actions(self, states: Array, previous_actions: Array) -> Array:
        actions = []
        for index, params in enumerate(self.params):
            desired = -1.5 * states[index, 3:]
            projected, _ = project_action(
                desired, previous_actions[index], params, self.learning
            )
            actions.append(projected)
        return np.vstack(actions)

    def filter(
        self, states: Array, nominal_actions: Array, previous_actions: Array
    ) -> tuple[Array, CentralSafetyDiagnostics, Array, Array]:
        start = perf_counter()
        diagnostics = CentralSafetyDiagnostics()
        lower, upper = self._dynamic_bounds(previous_actions)
        nominal = np.clip(np.asarray(nominal_actions, dtype=float).ravel(), lower, upper)
        matrix, constraint_lower, pairwise_h, obstacle_h = self.constraints(
            states, previous_actions
        )
        if self.robust_sampled_data_bounds is not None:
            certificate = certify_pointwise_rate_feasibility(
                matrix,
                constraint_lower,
                np.zeros(matrix.shape[0]),
                previous_actions,
                self.params,
                self.learning.dt,
                tolerance=self.learning.qp_feasibility_tolerance,
            )
            diagnostics.pointwise_feasibility_margin = (
                certificate.maximum_minimum_residual
            )
            if certificate.maximum_minimum_residual > 0.0:
                constraint_lower = constraint_lower + (
                    min(
                        self.feasibility_reserve_cap,
                        self.feasibility_reserve_fraction
                        * certificate.maximum_minimum_residual,
                    )
                )
        if matrix.shape[0] == 0:
            diagnostics.status = "no_constraints"
            diagnostics.solve_time_ms = 1000.0 * (perf_counter() - start)
            return nominal.reshape((-1, 3)), diagnostics, pairwise_h, obstacle_h

        nominal_residual = matrix @ nominal - constraint_lower
        if np.min(nominal_residual) >= -self.learning.qp_feasibility_tolerance:
            diagnostics.status = "nominal_feasible"
            diagnostics.minimum_constraint_residual = float(np.min(nominal_residual))
            diagnostics.solve_time_ms = 1000.0 * (perf_counter() - start)
            diagnostics.deadline_missed = diagnostics.solve_time_ms > self.learning.qp_deadline_ms
            return nominal.reshape((-1, 3)), diagnostics, pairwise_h, obstacle_h

        scale = np.tile(self.learning.action_scale, self.scenario.agent_count)
        weights = np.repeat(self.priority_weights, 3)

        def objective(action: Array) -> float:
            difference = (action - nominal) / scale
            return 0.5 * float(np.sum(weights * difference * difference))

        def jacobian(action: Array) -> Array:
            return weights * (action - nominal) / (scale * scale)

        result = minimize(
            objective,
            x0=nominal,
            jac=jacobian,
            method="SLSQP",
            bounds=Bounds(lower, upper),
            constraints=(
                LinearConstraint(
                    matrix,
                    lb=constraint_lower,
                    ub=np.full(constraint_lower.shape, np.inf),
                ),
            ),
            options={"ftol": 1e-11, "maxiter": 120, "disp": False},
        )
        diagnostics.solve_time_ms = 1000.0 * (perf_counter() - start)
        diagnostics.deadline_missed = diagnostics.solve_time_ms > self.learning.qp_deadline_ms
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
            diagnostics.minimum_constraint_residual = float(np.min(residual))
            diagnostics.intervention_norm_normalized = float(
                np.linalg.norm((candidate - nominal) / scale)
            )
            return candidate.reshape((-1, 3)), diagnostics, pairwise_h, obstacle_h

        fallback = self._emergency_actions(states, previous_actions).ravel()
        fallback_residual = matrix @ fallback - constraint_lower
        diagnostics.status = "fallback"
        diagnostics.fallback_used = True
        diagnostics.reason = str(result.message)
        diagnostics.minimum_constraint_residual = float(np.min(fallback_residual))
        diagnostics.intervention_norm_normalized = float(
            np.linalg.norm((fallback - nominal) / scale)
        )
        return fallback.reshape((-1, 3)), diagnostics, pairwise_h, obstacle_h


class EqualResponsibilityHOCBFFilter(CentralizedHOCBFFilter):
    """Matched decentralized-responsibility HOCBF baseline.

    Each pairwise centralized row ``a_i u_i + a_j u_j >= b`` is replaced by
    the two independent half-responsibility rows ``a_i u_i >= b/2`` and
    ``a_j u_j >= b/2``.  Solving the resulting block-separable constraints in
    one numerical call is equivalent to equal-responsibility local QPs while
    keeping the same dynamics, robust margins, rate box, and solver tolerances
    as the centralized implementation.

    This is the literature-aligned DRCBF comparison used by recent multi-UAV
    feasibility studies.  It is not an implementation of their additional
    sign-consistency/FECBF mechanism.
    """

    def constraints(
        self, states: Array, previous_actions: Array | None = None
    ) -> tuple[Array, Array, Array, Array]:
        matrix, lower, pairwise_h, obstacle_h = super().constraints(
            states, previous_actions
        )
        pair_count = len(self.pairs)
        if pair_count == 0:
            return matrix, lower, pairwise_h, obstacle_h

        split_rows: list[Array] = []
        split_lower: list[float] = []
        for pair_index, (first, second) in enumerate(self.pairs):
            centralized_row = matrix[pair_index]
            first_row = np.zeros_like(centralized_row)
            first_row[3 * first : 3 * first + 3] = centralized_row[
                3 * first : 3 * first + 3
            ]
            second_row = np.zeros_like(centralized_row)
            second_row[3 * second : 3 * second + 3] = centralized_row[
                3 * second : 3 * second + 3
            ]
            split_rows.extend((first_row, second_row))
            split_lower.extend((0.5 * lower[pair_index],) * 2)

        remaining_rows = matrix[pair_count:]
        remaining_lower = lower[pair_count:]
        return (
            np.vstack([*split_rows, *remaining_rows]),
            np.concatenate(
                [np.asarray(split_lower, dtype=float), remaining_lower]
            ),
            pairwise_h,
            obstacle_h,
        )


def _circulation_reference_terms(
    clearance: float,
    outward: Array,
    nominal_direction: Array,
    input_magnitude: float,
    *,
    activation_clearance: float = 0.9,
    sigmoid_gain: float = 30.0,
    circulation_ratio: float = 0.7,
) -> tuple[Array, float, float]:
    """Evaluate the released circulation direction, sigmoid, and threshold."""

    outward_xy = np.asarray(outward, dtype=float)[:2]
    nominal_xy = np.asarray(nominal_direction, dtype=float)[:2]
    outward_norm = float(np.linalg.norm(outward_xy))
    nominal_norm = float(np.linalg.norm(nominal_xy))
    if outward_norm <= 1e-12 or nominal_norm <= 1e-12:
        raise ValueError("circulation directions must be nonzero")
    outward_xy = outward_xy / outward_norm
    nominal_xy = nominal_xy / nominal_norm
    tangent = np.array([-outward_xy[1], outward_xy[0], 0.0])
    bb = float(
        np.cos(np.pi / 8.0)
        / (1.0 / activation_clearance + 3.66 / sigmoid_gain)
    )
    cos_psi = float(nominal_xy @ (-outward_xy))
    coefficient = float(
        np.tanh(
            0.5
            * sigmoid_gain
            * (cos_psi / max(float(clearance), bb) - 1.0 / activation_clearance)
        )
    )
    circulation_magnitude = circulation_ratio * input_magnitude / np.sqrt(2.0)
    threshold = 0.5 * (
        (circulation_magnitude - input_magnitude)
        + (circulation_magnitude + input_magnitude) * coefficient
    )
    return tangent, coefficient, float(threshold)


class CirculationEmbeddedHOCBFFilter(EqualResponsibilityHOCBFFilter):
    """Matched acceleration-level adaptation of Keyumarsi et al. (2025).

    The released reference controller rotates the outward CBF gradient by
    ``pi/2``, activates a signed tangential constraint with a sigmoid, and
    holds the circulation direction until the robot makes 0.3 m of goal
    progress.  Here the same construction is applied in the horizontal plane
    to the closest analytic pair/obstacle boundary.  Because this simulator
    commands rate-limited acceleration rather than unconstrained planar
    velocity, the reference input magnitude is replaced by the reachable
    tangential acceleration in the current dynamic rate box. A candidate
    circulation row is admitted only when the exact current input-polytope
    certificate remains feasible; otherwise the hard HOCBF rows retain
    priority and the rejection is logged.

    Reference implementation (MIT license):
    https://github.com/sh-keyumarsi/Circulation-embedded-CBF
    """

    def __init__(
        self,
        *args: object,
        circulation_activation_clearance: float = 0.9,
        circulation_sigmoid_gain: float = 30.0,
        circulation_ratio: float = 0.7,
        circulation_release_progress: float = 0.3,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        values = (
            circulation_activation_clearance,
            circulation_sigmoid_gain,
            circulation_ratio,
            circulation_release_progress,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("circulation parameters must be finite and positive")
        if circulation_ratio > 1.0:
            raise ValueError("circulation ratio must not exceed one")
        self.circulation_activation_clearance = float(
            circulation_activation_clearance
        )
        self.circulation_sigmoid_gain = float(circulation_sigmoid_gain)
        self.circulation_ratio = float(circulation_ratio)
        self.circulation_release_progress = float(circulation_release_progress)
        self._circulation_holding = np.zeros(
            self.scenario.agent_count, dtype=bool
        )
        self._circulation_start_goal_distance = np.zeros(
            self.scenario.agent_count, dtype=float
        )
        self._circulation_nominal_actions = np.zeros(
            (self.scenario.agent_count, 3), dtype=float
        )
        self._circulation_previous_actions = np.zeros_like(
            self._circulation_nominal_actions
        )
        self._circulation_targets = self.scenario.goal_positions.copy()
        self._last_circulation_active_agents = 0
        self._last_circulation_rejected_agents = 0

    @property
    def circulation_holding(self) -> NDArray[np.bool_]:
        return self._circulation_holding.copy()

    def set_navigation_targets(self, targets: Array) -> None:
        """Supply the active waypoint or goal used by the nominal controller."""

        candidate = np.asarray(targets, dtype=float)
        expected = (self.scenario.agent_count, 3)
        if candidate.shape != expected or not np.all(np.isfinite(candidate)):
            raise ValueError(f"navigation targets must be finite with shape {expected}")
        changed = np.linalg.norm(candidate - self._circulation_targets, axis=1) > 1e-10
        self._circulation_holding[changed] = False
        self._circulation_targets = candidate.copy()

    def _closest_horizontal_boundary(
        self, states: Array, agent: int
    ) -> tuple[float, Array] | None:
        position = states[agent, :3]
        candidates: list[tuple[float, Array]] = []
        for other in range(self.scenario.agent_count):
            if other == agent:
                continue
            displacement = position - states[other, :3]
            horizontal_norm = float(np.linalg.norm(displacement[:2]))
            if horizontal_norm <= 1e-12:
                continue
            clearance = float(
                np.linalg.norm(displacement) - self.scenario.minimum_separation
            )
            outward = np.array(
                [displacement[0] / horizontal_norm, displacement[1] / horizontal_norm, 0.0]
            )
            candidates.append((clearance, outward))
        for obstacle in self.scenario.obstacles:
            displacement = position - obstacle.center
            horizontal_norm = float(np.linalg.norm(displacement[:2]))
            if horizontal_norm <= 1e-12:
                continue
            clearance = float(
                np.linalg.norm(displacement)
                - (obstacle.effective_radius + self.safety_distance_buffer)
            )
            outward = np.array(
                [displacement[0] / horizontal_norm, displacement[1] / horizontal_norm, 0.0]
            )
            candidates.append((clearance, outward))
        return min(candidates, key=lambda item: item[0]) if candidates else None

    def _circulation_rows(self, states: Array) -> tuple[list[Array], list[float]]:
        count = self.scenario.agent_count
        lower, upper = self._dynamic_bounds(self._circulation_previous_actions)
        rows: list[Array] = []
        bounds: list[float] = []
        active = 0
        for agent in range(count):
            boundary = self._closest_horizontal_boundary(states, agent)
            if boundary is None:
                self._circulation_holding[agent] = False
                continue
            clearance, outward = boundary
            goal_distance = float(
                np.linalg.norm(states[agent, :3] - self._circulation_targets[agent])
            )
            if (
                self._circulation_holding[agent]
                and goal_distance
                < self._circulation_start_goal_distance[agent]
                - self.circulation_release_progress
            ):
                self._circulation_holding[agent] = False
            if (
                not self._circulation_holding[agent]
                and clearance > self.circulation_activation_clearance
            ):
                continue

            nominal = self._circulation_nominal_actions[agent]
            nominal_norm = float(np.linalg.norm(nominal[:2]))
            if nominal_norm <= 1e-12:
                nominal_direction = (
                    self._circulation_targets[agent, :2] - states[agent, :2]
                )
                nominal_norm = float(np.linalg.norm(nominal_direction))
                if nominal_norm <= 1e-12:
                    continue
                nominal_horizontal = nominal_direction / nominal_norm
            else:
                nominal_horizontal = nominal[:2] / nominal_norm
            params = self.params[agent]
            drift = (
                -params.actual_drag * states[agent, 3:]
                + params.wind_acceleration
            )
            provisional_tangent = np.array([-outward[1], outward[0], 0.0])
            command_row = provisional_tangent * params.control_effectiveness
            local_lower = lower[3 * agent : 3 * agent + 3]
            local_upper = upper[3 * agent : 3 * agent + 3]
            reachable = float(
                provisional_tangent @ drift
                + np.sum(
                    np.maximum(command_row * local_lower, command_row * local_upper)
                )
            )
            input_magnitude = max(reachable, 0.0)
            if input_magnitude <= 1e-12:
                continue
            tangent, coefficient, threshold = _circulation_reference_terms(
                clearance,
                outward,
                nominal_horizontal,
                input_magnitude,
                activation_clearance=self.circulation_activation_clearance,
                sigmoid_gain=self.circulation_sigmoid_gain,
                circulation_ratio=self.circulation_ratio,
            )
            command_row = tangent * params.control_effectiveness
            if self._circulation_holding[agent]:
                threshold = self.circulation_ratio * input_magnitude / np.sqrt(2.0)
            elif coefficient > 0.99:
                self._circulation_holding[agent] = True
                self._circulation_start_goal_distance[agent] = goal_distance
            row = np.zeros(3 * count)
            row[3 * agent : 3 * agent + 3] = command_row
            rows.append(row)
            bounds.append(float(threshold - tangent @ drift))
            active += 1
        self._last_circulation_active_agents = active
        return rows, bounds

    def constraints(
        self, states: Array, previous_actions: Array | None = None
    ) -> tuple[Array, Array, Array, Array]:
        matrix, lower, pairwise_h, obstacle_h = super().constraints(
            states, previous_actions
        )
        circulation_rows, circulation_lower = self._circulation_rows(states)
        self._last_circulation_rejected_agents = 0
        if circulation_rows:
            candidate_matrix = np.vstack([matrix, *circulation_rows])
            candidate_lower = np.concatenate(
                [lower, np.asarray(circulation_lower, dtype=float)]
            )
            prior = (
                np.zeros((self.scenario.agent_count, 3))
                if previous_actions is None
                else np.asarray(previous_actions, dtype=float)
            )
            certificate = certify_pointwise_rate_feasibility(
                candidate_matrix,
                candidate_lower,
                np.zeros(candidate_matrix.shape[0]),
                prior,
                self.params,
                self.learning.dt,
                tolerance=self.learning.qp_feasibility_tolerance,
            )
            if certificate.feasible:
                matrix = candidate_matrix
                lower = candidate_lower
            else:
                self._last_circulation_rejected_agents = len(circulation_rows)
                self._last_circulation_active_agents = 0
        return matrix, lower, pairwise_h, obstacle_h

    def filter(
        self, states: Array, nominal_actions: Array, previous_actions: Array
    ) -> tuple[Array, CentralSafetyDiagnostics, Array, Array]:
        self._circulation_nominal_actions = np.asarray(
            nominal_actions, dtype=float
        ).copy()
        self._circulation_previous_actions = np.asarray(
            previous_actions, dtype=float
        ).copy()
        applied, diagnostics, pairwise_h, obstacle_h = super().filter(
            states, nominal_actions, previous_actions
        )
        diagnostics.circulation_active_agents = (
            self._last_circulation_active_agents
        )
        diagnostics.circulation_holding_agents = int(
            np.count_nonzero(self._circulation_holding)
        )
        diagnostics.circulation_rejected_agents = (
            self._last_circulation_rejected_agents
        )
        return applied, diagnostics, pairwise_h, obstacle_h


class SuccessorFeasibleHOCBFFilter(CentralizedHOCBFFilter):
    """One-step robust predecessor projection with a stored next action.

    The decision contains the action applied now and one rate-feasible action
    certified at a conservative predicted successor center.  The successor
    rows use prediction-error radii that include current sensing error and one
    hold of process acceleration.  This closes the immediate failure exposed
    by a merely pointwise LP, but it is intentionally not called a recursive
    feasibility theorem: the stored action is not yet constrained to end in a
    controlled-invariant terminal set.
    """

    def __init__(
        self,
        params: Sequence[UAVParams],
        learning: LearningParams,
        scenario: MultiUAVScenario,
        priority_weights: Array | None = None,
        safety_distance_buffer: float = 0.0,
        robust_sampled_data_bounds: RobustSampledDataBounds | None = None,
        velocity_norm_bound: float | None = None,
        *,
        scp_iterations: int = 6,
        backup_weight: float = 0.05,
    ) -> None:
        if robust_sampled_data_bounds is None:
            raise ValueError("successor feasibility requires robust sampled-data bounds")
        if scp_iterations < 1:
            raise ValueError("scp_iterations must be positive")
        if not np.isfinite(backup_weight) or backup_weight <= 0.0:
            raise ValueError("backup_weight must be finite and positive")
        super().__init__(
            params,
            learning,
            scenario,
            priority_weights=priority_weights,
            safety_distance_buffer=safety_distance_buffer,
            robust_sampled_data_bounds=robust_sampled_data_bounds,
            velocity_norm_bound=velocity_norm_bound,
            feasibility_reserve_fraction=0.0,
        )
        self.scp_iterations = int(scp_iterations)
        self.backup_weight = float(backup_weight)
        self._successor_filter = CentralizedHOCBFFilter(
            params,
            learning,
            scenario,
            priority_weights=self.priority_weights,
            safety_distance_buffer=safety_distance_buffer,
            robust_sampled_data_bounds=successor_robust_bounds(
                robust_sampled_data_bounds
            ),
            velocity_norm_bound=velocity_norm_bound,
            feasibility_reserve_fraction=0.0,
        )
        self._certified_backup_action: Array | None = None

    def discard_internal_backup(self) -> None:
        """Drop a successor action when another certified executor takes over."""

        self._certified_backup_action = None

    def _predicted_successor(self, states: Array, actions: Array) -> Array:
        return np.vstack(
            [
                rk4_step(
                    np.asarray(states[index], dtype=float),
                    np.asarray(actions[index], dtype=float),
                    self.learning.dt,
                    self.params[index],
                )
                for index in range(self.scenario.agent_count)
            ]
        )

    def _certify_successor_rows(
        self,
        matrix: Array,
        constraint_lower: Array,
        previous_actions: Array,
    ) -> tuple[bool, float, Array]:
        """Certify feasibility after exactly pruning universal box rows."""

        held_action = np.asarray(previous_actions, dtype=float).ravel()
        held_residual = matrix @ held_action - constraint_lower
        held_margin = (
            float(np.min(held_residual)) if held_residual.size else np.inf
        )
        if held_margin >= -self.learning.qp_feasibility_tolerance:
            return True, held_margin, held_action.copy()
        lower, upper = self._successor_filter._dynamic_bounds(previous_actions)
        worst_box_residual = np.sum(
            np.where(matrix >= 0.0, matrix * lower, matrix * upper), axis=1
        ) - constraint_lower
        relevant = worst_box_residual < 0.0
        certificate = certify_pointwise_rate_feasibility(
            matrix[relevant],
            constraint_lower[relevant],
            np.zeros(int(np.sum(relevant))),
            previous_actions,
            self.params,
            self.learning.dt,
            tolerance=self.learning.qp_feasibility_tolerance,
        )
        witness = certificate.witness_action
        full_residual = matrix @ witness - constraint_lower
        margin = float(np.min(full_residual)) if full_residual.size else np.inf
        return (
            bool(
                certificate.feasible
                and margin >= -self.learning.qp_feasibility_tolerance
            ),
            margin,
            witness,
        )

    def _project_current(
        self,
        nominal: Array,
        previous_actions: Array,
        matrix: Array,
        constraint_lower: Array,
    ) -> tuple[Array, CentralSafetyDiagnostics]:
        """Project the current action without a redundant max-min LP."""

        diagnostics = CentralSafetyDiagnostics()
        count = self.scenario.agent_count
        lower, upper = self._dynamic_bounds(previous_actions)
        candidate_nominal = np.clip(nominal, lower, upper)
        residual = matrix @ candidate_nominal - constraint_lower
        tolerance = self.learning.qp_feasibility_tolerance
        if residual.size == 0 or np.min(residual) >= -tolerance:
            diagnostics.status = "nominal_feasible"
            diagnostics.minimum_constraint_residual = (
                float(np.min(residual)) if residual.size else np.inf
            )
            return candidate_nominal.reshape((count, 3)), diagnostics

        # The predecessor LP from k-1 supplies a rate-feasible witness for k.
        # If it also satisfies the freshly measured robust rows, every convex
        # blend with the clipped nominal remains inside the action box.  The
        # largest row-feasible blend is an exact one-dimensional projection and
        # avoids a general QP in the common active-constraint path.
        if self._certified_backup_action is not None:
            witness = self._certified_backup_action.ravel()
            inside_box = bool(
                np.all(witness >= lower - 1e-10)
                and np.all(witness <= upper + 1e-10)
            )
            witness_residual = matrix @ witness - constraint_lower
            if inside_box and np.min(witness_residual) >= tolerance:
                decreasing = residual < tolerance
                blend = 1.0
                if np.any(decreasing):
                    denominators = witness_residual[decreasing] - residual[decreasing]
                    candidates = (
                        witness_residual[decreasing] - tolerance
                    ) / denominators
                    blend = float(np.clip(np.min(candidates), 0.0, 1.0))
                projected = witness + blend * (candidate_nominal - witness)
                projected_residual = matrix @ projected - constraint_lower
                if np.min(projected_residual) >= -tolerance:
                    scale = np.tile(self.learning.action_scale, count)
                    diagnostics.status = "certified_witness_line"
                    diagnostics.minimum_constraint_residual = float(
                        np.min(projected_residual)
                    )
                    diagnostics.intervention_norm_normalized = float(
                        np.linalg.norm((projected - candidate_nominal) / scale)
                    )
                    return projected.reshape((count, 3)), diagnostics

        # If the carried witness is not feasible under the fresh measurement,
        # use the compiled max-min LP to distinguish a changed-but-feasible
        # polytope from a genuinely empty one.  Its witness supports the same
        # exact line projection and avoids an expensive failed SLSQP solve.
        certificate = certify_pointwise_rate_feasibility(
            matrix,
            constraint_lower,
            np.zeros(matrix.shape[0]),
            previous_actions,
            self.params,
            self.learning.dt,
            tolerance=tolerance,
        )
        diagnostics.pointwise_feasibility_margin = (
            certificate.maximum_minimum_residual
        )
        if not certificate.feasible:
            diagnostics.status = "current_polytope_infeasible"
            diagnostics.fallback_used = True
            diagnostics.reason = certificate.solver_message
            diagnostics.minimum_constraint_residual = (
                certificate.maximum_minimum_residual
            )
            return candidate_nominal.reshape((count, 3)), diagnostics
        witness = certificate.witness_action
        witness_residual = matrix @ witness - constraint_lower
        decreasing = residual < tolerance
        blend = 1.0
        if np.any(decreasing):
            denominators = witness_residual[decreasing] - residual[decreasing]
            candidates = (
                witness_residual[decreasing] - tolerance
            ) / denominators
            blend = float(np.clip(np.min(candidates), 0.0, 1.0))
        projected = witness + blend * (candidate_nominal - witness)
        projected_residual = matrix @ projected - constraint_lower
        if np.min(projected_residual) >= -tolerance:
            scale = np.tile(self.learning.action_scale, count)
            diagnostics.status = "pointwise_witness_line"
            diagnostics.minimum_constraint_residual = float(
                np.min(projected_residual)
            )
            diagnostics.intervention_norm_normalized = float(
                np.linalg.norm((projected - candidate_nominal) / scale)
            )
            return projected.reshape((count, 3)), diagnostics

        scale = np.tile(self.learning.action_scale, count)
        weights = np.repeat(self.priority_weights, 3)

        def objective(action: Array) -> float:
            difference = (action - candidate_nominal) / scale
            return 0.5 * float(np.sum(weights * difference * difference))

        def jacobian(action: Array) -> Array:
            return weights * (action - candidate_nominal) / (scale * scale)

        result = minimize(
            objective,
            x0=candidate_nominal,
            jac=jacobian,
            method="SLSQP",
            bounds=Bounds(lower, upper),
            constraints=(
                LinearConstraint(
                    matrix,
                    lb=constraint_lower,
                    ub=np.full(constraint_lower.shape, np.inf),
                ),
            ),
            options={"ftol": 1e-11, "maxiter": 120, "disp": False},
        )
        candidate = np.asarray(result.x, dtype=float)
        candidate_residual = matrix @ candidate - constraint_lower
        feasible = bool(
            result.success
            and np.all(np.isfinite(candidate))
            and np.all(candidate >= lower - 1e-8)
            and np.all(candidate <= upper + 1e-8)
            and np.min(candidate_residual) >= -tolerance
        )
        if feasible:
            diagnostics.status = "solved"
            diagnostics.minimum_constraint_residual = float(
                np.min(candidate_residual)
            )
            diagnostics.intervention_norm_normalized = float(
                np.linalg.norm((candidate - candidate_nominal) / scale)
            )
            return candidate.reshape((count, 3)), diagnostics
        diagnostics.status = "current_projection_failed"
        diagnostics.fallback_used = True
        diagnostics.reason = str(result.message)
        diagnostics.minimum_constraint_residual = float(
            np.min(candidate_residual)
        )
        return candidate_nominal.reshape((count, 3)), diagnostics

    def filter(
        self, states: Array, nominal_actions: Array, previous_actions: Array
    ) -> tuple[Array, CentralSafetyDiagnostics, Array, Array]:
        start = perf_counter()
        count = self.scenario.agent_count
        variable_count = 3 * count
        tolerance = self.learning.qp_feasibility_tolerance
        current_lower, current_upper = self._dynamic_bounds(previous_actions)
        nominal = np.clip(
            np.asarray(nominal_actions, dtype=float).ravel(),
            current_lower,
            current_upper,
        )
        # Fast path: solve the ordinary current projection, then certify its
        # predicted successor with one LP.  The more expensive coupled repair
        # is needed only near the boundary of the predecessor set.
        matrix, constraint_lower, pairwise_h, obstacle_h = self.constraints(
            states, previous_actions
        )
        fast_action, fast_diagnostics = self._project_current(
            nominal, previous_actions, matrix, constraint_lower
        )
        if fast_diagnostics.fallback_used:
            return self._use_backup_or_fallback(
                states,
                nominal,
                previous_actions,
                matrix,
                constraint_lower,
                pairwise_h,
                obstacle_h,
                fast_diagnostics,
                start,
                "current robust input polytope is infeasible",
            )

        fast_flat = fast_action.ravel()
        fast_predicted = self._predicted_successor(states, fast_action)
        fast_matrix, fast_lower, _, _ = self._successor_filter.constraints(
            fast_predicted, fast_action
        )
        fast_feasible, fast_margin, fast_witness = self._certify_successor_rows(
            fast_matrix, fast_lower, fast_action
        )
        if fast_feasible:
            fast_diagnostics.status = "successor_fast_path"
            fast_diagnostics.successor_feasibility_margin = fast_margin
            fast_diagnostics.solve_time_ms = 1000.0 * (perf_counter() - start)
            fast_diagnostics.deadline_missed = (
                fast_diagnostics.solve_time_ms > self.learning.qp_deadline_ms
            )
            self._certified_backup_action = (
                fast_witness.reshape((count, 3)).copy()
            )
            return fast_action, fast_diagnostics, pairwise_h, obstacle_h

        diagnostics = fast_diagnostics
        action_reference = fast_flat.copy()
        action_limits = np.concatenate(
            [item.acceleration_limit for item in self.params]
        )
        rate_delta = np.concatenate(
            [
                item.acceleration_rate_limit * self.learning.dt
                for item in self.params
            ]
        )
        scale = np.tile(self.learning.action_scale, count)
        weights = np.repeat(self.priority_weights, 3)
        rate_matrix = np.hstack(
            [-np.eye(variable_count), np.eye(variable_count)]
        )
        current_block = np.hstack(
            [matrix, np.zeros((matrix.shape[0], variable_count))]
        )
        decision_lower = np.concatenate([current_lower, -action_limits])
        decision_upper = np.concatenate([current_upper, action_limits])
        last_reason = "successor projection did not converge"

        for _ in range(self.scp_iterations):
            predicted = self._predicted_successor(
                states, action_reference.reshape((count, 3))
            )
            successor_matrix, successor_lower, _, _ = (
                self._successor_filter.constraints(
                    predicted, action_reference.reshape((count, 3))
                )
            )
            (
                successor_feasible,
                _,
                successor_witness,
            ) = self._certify_successor_rows(
                successor_matrix,
                successor_lower,
                action_reference.reshape((count, 3)),
            )
            backup_reference = (
                successor_witness.copy()
                if successor_feasible
                else action_reference.copy()
            )
            backup_reference = np.clip(
                backup_reference, -action_limits, action_limits
            )
            backup_reference = np.minimum(
                np.maximum(backup_reference, action_reference - rate_delta),
                action_reference + rate_delta,
            )
            initial = np.concatenate([action_reference, backup_reference])
            successor_block = np.hstack(
                [
                    np.zeros((successor_matrix.shape[0], variable_count)),
                    successor_matrix,
                ]
            )

            def objective(decision: Array) -> float:
                current = decision[:variable_count]
                backup = decision[variable_count:]
                tracking = (current - nominal) / scale
                continuation = (backup - current) / scale
                return 0.5 * float(
                    np.sum(weights * tracking * tracking)
                    + self.backup_weight
                    * np.sum(weights * continuation * continuation)
                )

            def jacobian(decision: Array) -> Array:
                current = decision[:variable_count]
                backup = decision[variable_count:]
                continuation = self.backup_weight * weights * (
                    current - backup
                ) / (scale * scale)
                current_gradient = (
                    weights * (current - nominal) / (scale * scale)
                    + continuation
                )
                backup_gradient = -continuation
                return np.concatenate([current_gradient, backup_gradient])

            constraints: list[LinearConstraint] = [
                LinearConstraint(
                    current_block,
                    lb=constraint_lower,
                    ub=np.full(constraint_lower.shape, np.inf),
                ),
                LinearConstraint(rate_matrix, lb=-rate_delta, ub=rate_delta),
            ]
            if successor_matrix.shape[0]:
                constraints.append(
                    LinearConstraint(
                        successor_block,
                        lb=successor_lower,
                        ub=np.full(successor_lower.shape, np.inf),
                    )
                )
            result = minimize(
                objective,
                x0=initial,
                jac=jacobian,
                method="SLSQP",
                bounds=Bounds(decision_lower, decision_upper),
                constraints=tuple(constraints),
                options={"ftol": 1e-10, "maxiter": 160, "disp": False},
            )
            if result.x is None or not np.all(np.isfinite(result.x)):
                last_reason = str(result.message)
                continue
            candidate = np.asarray(result.x[:variable_count], dtype=float)
            backup = np.asarray(result.x[variable_count:], dtype=float)
            candidate_residual = matrix @ candidate - constraint_lower
            predicted_exact = self._predicted_successor(
                states, candidate.reshape((count, 3))
            )
            exact_matrix, exact_lower, _, _ = self._successor_filter.constraints(
                predicted_exact, candidate.reshape((count, 3))
            )
            exact_residual = exact_matrix @ backup - exact_lower
            rate_residual = rate_delta - np.abs(backup - candidate)
            (
                exact_certificate_feasible,
                exact_certificate_margin,
                _,
            ) = self._certify_successor_rows(
                exact_matrix,
                exact_lower,
                candidate.reshape((count, 3)),
            )
            diagnostics.successor_feasibility_margin = exact_certificate_margin
            feasible = bool(
                result.success
                and np.min(candidate_residual) >= -tolerance
                and (exact_residual.size == 0 or np.min(exact_residual) >= -tolerance)
                and np.min(rate_residual) >= -1e-8
                and exact_certificate_feasible
            )
            if feasible:
                diagnostics.status = "successor_feasible"
                diagnostics.minimum_constraint_residual = float(
                    np.min(candidate_residual)
                )
                diagnostics.intervention_norm_normalized = float(
                    np.linalg.norm((candidate - nominal) / scale)
                )
                diagnostics.solve_time_ms = 1000.0 * (perf_counter() - start)
                diagnostics.deadline_missed = (
                    diagnostics.solve_time_ms > self.learning.qp_deadline_ms
                )
                self._certified_backup_action = backup.reshape((count, 3)).copy()
                return (
                    candidate.reshape((count, 3)),
                    diagnostics,
                    pairwise_h,
                    obstacle_h,
                )
            action_reference = candidate
            last_reason = str(result.message)

        return self._use_backup_or_fallback(
            states,
            nominal,
            previous_actions,
            matrix,
            constraint_lower,
            pairwise_h,
            obstacle_h,
            diagnostics,
            start,
            last_reason,
        )

    def _use_backup_or_fallback(
        self,
        states: Array,
        nominal: Array,
        previous_actions: Array,
        matrix: Array,
        constraint_lower: Array,
        pairwise_h: Array,
        obstacle_h: Array,
        diagnostics: CentralSafetyDiagnostics,
        start: float,
        reason: str,
    ) -> tuple[Array, CentralSafetyDiagnostics, Array, Array]:
        scale = np.tile(self.learning.action_scale, self.scenario.agent_count)
        if self._certified_backup_action is not None:
            backup = self._certified_backup_action.copy()
            self._certified_backup_action = None
            residual = matrix @ backup.ravel() - constraint_lower
            predicted = self._predicted_successor(states, backup)
            successor_matrix, successor_lower, _, _ = (
                self._successor_filter.constraints(predicted, backup)
            )
            (
                successor_feasible,
                successor_margin,
                successor_witness,
            ) = self._certify_successor_rows(
                successor_matrix, successor_lower, backup
            )
            diagnostics.successor_feasibility_margin = successor_margin
            if successor_feasible:
                self._certified_backup_action = (
                    successor_witness.reshape(
                        (self.scenario.agent_count, 3)
                    ).copy()
                )
            diagnostics.status = "certified_backup"
            diagnostics.certified_backup_used = True
            diagnostics.fallback_used = not successor_feasible
            diagnostics.reason = reason
            diagnostics.minimum_constraint_residual = float(np.min(residual))
            diagnostics.intervention_norm_normalized = float(
                np.linalg.norm((backup.ravel() - nominal) / scale)
            )
            diagnostics.solve_time_ms = 1000.0 * (perf_counter() - start)
            diagnostics.deadline_missed = (
                diagnostics.solve_time_ms > self.learning.qp_deadline_ms
            )
            return backup, diagnostics, pairwise_h, obstacle_h

        fallback = self._emergency_actions(states, previous_actions).ravel()
        residual = matrix @ fallback - constraint_lower
        diagnostics.status = "fallback"
        diagnostics.fallback_used = True
        diagnostics.reason = reason
        diagnostics.minimum_constraint_residual = float(np.min(residual))
        diagnostics.intervention_norm_normalized = float(
            np.linalg.norm((fallback - nominal) / scale)
        )
        diagnostics.solve_time_ms = 1000.0 * (perf_counter() - start)
        diagnostics.deadline_missed = (
            diagnostics.solve_time_ms > self.learning.qp_deadline_ms
        )
        return (
            fallback.reshape((-1, 3)),
            diagnostics,
            pairwise_h,
            obstacle_h,
        )


def _default_multi_params(agent_count: int) -> tuple[UAVParams, ...]:
    params: list[UAVParams] = []
    for index in range(agent_count):
        wind_sign = 1.0 if index % 2 == 0 else -1.0
        params.append(
            UAVParams(
                actual_drag=np.array([0.22, 0.16, 0.27]) * (1.0 + 0.03 * index),
                control_effectiveness=np.array([0.92, 1.05, 0.90])
                * (1.0 - 0.02 * index),
                wind_acceleration=wind_sign * np.array([0.08, -0.06, 0.04]),
                acceleration_rate_limit=np.full(3, 12.0),
            )
        )
    return tuple(params)


def default_multi_uav_params(agent_count: int) -> tuple[UAVParams, ...]:
    """Return the deterministic plant set used by fixed multi-UAV cases."""

    if agent_count < 2:
        raise ValueError("multi-UAV parameters require at least two agents")
    return _default_multi_params(agent_count)


def _rk4_step_with_process_acceleration(
    state: Array,
    action: Array,
    dt: float,
    params: UAVParams,
    process_acceleration: Array,
) -> Array:
    disturbance = np.concatenate([np.zeros(3), process_acceleration])

    def derivative(value: Array) -> Array:
        return uav_dynamics(value, action, params) + disturbance

    k1 = derivative(state)
    k2 = derivative(state + 0.5 * dt * k1)
    k3 = derivative(state + 0.5 * dt * k2)
    k4 = derivative(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def local_learning_observation(
    states: Array,
    target: Array,
    integral_error: Array,
    previous_applied_action: Array,
    agent: int,
    previous_safety_intervention: Array | None = None,
    previous_constraint_residual: float = 0.0,
    include_safety_memory: bool = False,
    obstacles: Sequence[Obstacle] = (),
    include_obstacle_context: bool = False,
    include_compact_obstacle_context: bool = False,
) -> Array:
    """Build the causal ego, nearest-neighbour, and optional safety-memory state."""

    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or states.shape[1] != 6 or states.shape[0] < 2:
        raise ValueError("local multi-UAV observations require states with shape (N, 6)")
    if not 0 <= agent < states.shape[0]:
        raise IndexError("agent index is outside the multi-UAV state array")
    candidates = [index for index in range(states.shape[0]) if index != agent]
    neighbour = min(
        candidates,
        key=lambda index: float(
            np.sum((states[agent, :3] - states[index, :3]) ** 2)
        ),
    )
    ego = learner_state(
        states[agent], target, integral_error, previous_applied_action
    )
    relative = np.concatenate(
        [
            states[neighbour, :3] - states[agent, :3],
            states[neighbour, 3:] - states[agent, 3:],
        ]
    )
    observation = np.concatenate([ego, relative])
    if include_obstacle_context and include_compact_obstacle_context:
        raise ValueError("choose either explicit or compact obstacle context")
    if include_obstacle_context or include_compact_obstacle_context:
        if obstacles:
            obstacle = min(
                obstacles,
                key=lambda item: float(
                    np.linalg.norm(item.center - states[agent, :3])
                    - item.effective_radius
                ),
            )
            values = [
                obstacle.center - states[agent, :3],
                np.array([obstacle.effective_radius]),
            ]
            if include_obstacle_context:
                values.append(np.array([1.0]))
            obstacle_context = np.concatenate(values)
        else:
            obstacle_context = np.zeros(5 if include_obstacle_context else 4)
        observation = np.concatenate([observation, obstacle_context])
    if not include_safety_memory:
        return observation
    intervention = (
        np.zeros(3)
        if previous_safety_intervention is None
        else np.asarray(previous_safety_intervention, dtype=float)
    )
    if intervention.shape != (3,) or not np.all(np.isfinite(intervention)):
        raise ValueError("previous safety intervention must be finite with shape (3,)")
    if not np.isfinite(previous_constraint_residual):
        raise ValueError("previous constraint residual must be finite")
    return np.concatenate(
        [observation, intervention, np.array([previous_constraint_residual])]
    )


def simulate_multi_uav(
    scenario: MultiUAVScenario,
    *,
    duration: float = 20.0,
    safety_enabled: bool = True,
    params: Sequence[UAVParams] | None = None,
    learning: LearningParams | None = None,
    noise: MultiUAVNoise | None = None,
    noise_seed: int = 0,
    safety_distance_buffer: float = 0.0,
    shared_actor: Callable[[Array], Array] | None = None,
    agent_actors: Sequence[Callable[[Array], Array]] | None = None,
    exploration_seed: int | None = None,
    safety_memory_enabled: bool = False,
    obstacle_context_enabled: bool = False,
    compact_obstacle_context_enabled: bool = False,
    velocity_filter_time_constant: float = 0.0,
    robust_sampled_data_bounds: RobustSampledDataBounds | None = None,
    velocity_norm_bound: float | None = None,
    robust_initial_admission: bool = True,
    initial_previous_actions: Array | None = None,
    measurement_error_sequence: Array | None = None,
    process_acceleration_sequence: Array | None = None,
    feasibility_reserve_fraction: float = 0.0,
    feasibility_reserve_cap: float = np.inf,
    successor_feasibility_enabled: bool = False,
    terminal_hover_backup_enabled: bool = False,
    finite_horizon_backup_enabled: bool = False,
    coordinated_backup_enabled: bool = False,
    coordinated_prefix_steps: int = 25,
    coordinated_braking_gain: float = 3.0,
    coordinated_terminal_guidance_slack: float = 0.0,
    coordinated_incremental_planner_enabled: bool = False,
    coordinated_planner_expansion_quota: int = 16,
    coordinated_handoff_lead_steps: int = 25,
    coordinated_planner_switch_tolerance: float | None = None,
    coordinated_measurement_tube_reset_enabled: bool = False,
    safety_filter_kind: str = "centralized",
) -> MultiUAVResult:
    """Simulate shared local control with an optional centralized safety filter.

    With ``shared_actor=None`` this is the original frozen per-agent LQI path.
    A WP3 actor receives the local observation and proposes a raw acceleration
    before command projection and the unchanged HOCBF-QP. Repair 2 optionally
    appends four delayed, causal safety-memory values.
    """

    if duration <= 0.0:
        raise ValueError("duration must be positive")
    if successor_feasibility_enabled and feasibility_reserve_fraction != 0.0:
        raise ValueError(
            "the successor-feasibility redesign cannot use the retired reserve"
        )
    if safety_filter_kind not in {
        "centralized",
        "equal_responsibility",
        "circulation_embedded",
    }:
        raise ValueError("unknown safety filter kind")
    if successor_feasibility_enabled and safety_filter_kind != "centralized":
        raise ValueError(
            "successor feasibility is only implemented for the centralized filter"
        )
    if terminal_hover_backup_enabled and not successor_feasibility_enabled:
        raise ValueError(
            "terminal hover backup requires successor feasibility"
        )
    if finite_horizon_backup_enabled and coordinated_backup_enabled:
        raise ValueError("choose one finite-horizon admission mechanism")
    backup_plan_enabled = (
        finite_horizon_backup_enabled or coordinated_backup_enabled
    )
    if backup_plan_enabled and (
        not safety_enabled
        or not successor_feasibility_enabled
        or not terminal_hover_backup_enabled
        or robust_sampled_data_bounds is None
    ):
        raise ValueError(
            "finite-horizon backup requires safety, successor feasibility, "
            "terminal backup, and robust bounds"
        )
    if backup_plan_enabled and velocity_filter_time_constant != 0.0:
        raise ValueError(
            "finite-horizon backup currently requires unfiltered measurements"
        )
    if coordinated_backup_enabled and coordinated_prefix_steps < 2:
        raise ValueError("coordinated backup needs at least two prefix steps")
    if coordinated_incremental_planner_enabled and not coordinated_backup_enabled:
        raise ValueError("incremental coordinated planning requires coordinated backup")
    if (
        coordinated_measurement_tube_reset_enabled
        and not coordinated_incremental_planner_enabled
    ):
        raise ValueError("measurement tube reset requires incremental planning")
    if coordinated_planner_expansion_quota < 1:
        raise ValueError("coordinated planner expansion quota must be positive")
    if coordinated_handoff_lead_steps < 1:
        raise ValueError("coordinated handoff lead must be positive")
    planner_switch_tolerance = (
        scenario.waypoint_tolerance
        if coordinated_planner_switch_tolerance is None
        else float(coordinated_planner_switch_tolerance)
    )
    if not np.isfinite(planner_switch_tolerance) or planner_switch_tolerance < 0.0:
        raise ValueError("coordinated planner switch tolerance must be nonnegative")
    if (
        not np.isfinite(coordinated_braking_gain)
        or coordinated_braking_gain <= 0.0
    ):
        raise ValueError("coordinated braking gain must be finite and positive")
    if (
        not np.isfinite(coordinated_terminal_guidance_slack)
        or coordinated_terminal_guidance_slack < 0.0
    ):
        raise ValueError(
            "coordinated terminal guidance slack must be finite and non-negative"
        )
    if obstacle_context_enabled and compact_obstacle_context_enabled:
        raise ValueError("choose either explicit or compact obstacle context")
    if (
        not np.isfinite(velocity_filter_time_constant)
        or velocity_filter_time_constant < 0.0
    ):
        raise ValueError("velocity filter time constant must be finite and non-negative")
    learning = (
        LearningParams(hocbf_robust_margin=0.01)
        if learning is None
        else learning
    )
    noise = MultiUAVNoise() if noise is None else noise
    params = _default_multi_params(scenario.agent_count) if params is None else tuple(params)
    if len(params) != scenario.agent_count:
        raise ValueError("one parameter set is required per agent")
    if shared_actor is not None and agent_actors is not None:
        raise ValueError("provide either one shared actor or per-agent actors, not both")
    if agent_actors is not None and len(agent_actors) != scenario.agent_count:
        raise ValueError("one actor callable is required per agent")
    if robust_sampled_data_bounds is not None:
        if not np.isclose(
            robust_sampled_data_bounds.sample_period,
            learning.dt,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError(
                "robust sampled-data period must equal the controller period"
            )
        declared_noise = np.array(
            [
                noise.position_measurement_bound,
                noise.velocity_measurement_bound,
                noise.process_acceleration_bound,
            ]
        )
        certified_noise = np.array(
            [
                robust_sampled_data_bounds.position_error_inf,
                robust_sampled_data_bounds.velocity_error_inf,
                robust_sampled_data_bounds.process_acceleration_inf,
            ]
        )
        if np.any(declared_noise > certified_noise + 1e-12):
            raise ValueError(
                "simulation uncertainty exceeds the robust certificate bounds"
            )
    gains = [local_lqi_design(item, learning)[0] for item in params]
    common_filter_kwargs = {
        "safety_distance_buffer": safety_distance_buffer,
        "robust_sampled_data_bounds": robust_sampled_data_bounds,
        "velocity_norm_bound": velocity_norm_bound,
    }
    if successor_feasibility_enabled:
        safety_filter = SuccessorFeasibleHOCBFFilter(
            params, learning, scenario, **common_filter_kwargs
        )
    else:
        filter_type = {
            "centralized": CentralizedHOCBFFilter,
            "equal_responsibility": EqualResponsibilityHOCBFFilter,
            "circulation_embedded": CirculationEmbeddedHOCBFFilter,
        }[safety_filter_kind]
        safety_filter = filter_type(
            params,
            learning,
            scenario,
            **common_filter_kwargs,
            feasibility_reserve_fraction=feasibility_reserve_fraction,
            feasibility_reserve_cap=feasibility_reserve_cap,
        )
    terminal_certificate: MultiUAVHoverTerminalCertificate | None = None
    if terminal_hover_backup_enabled:
        if robust_sampled_data_bounds is None:
            raise ValueError("terminal hover backup requires robust bounds")
        terminal_certificate = certify_hover_terminal_set(
            scenario, params, robust_sampled_data_bounds
        )
        if not terminal_certificate.admitted:
            raise ValueError(
                "goal hover terminal set is not admissible: "
                + "; ".join(terminal_certificate.reasons)
            )
    steps = int(round(duration / learning.dt))
    count = scenario.agent_count
    if measurement_error_sequence is not None:
        measurement_error_sequence = np.asarray(
            measurement_error_sequence, dtype=float
        )
        if measurement_error_sequence.shape != (steps, count, 6):
            raise ValueError("measurement error sequence must have shape (steps,N,6)")
        if not np.all(np.isfinite(measurement_error_sequence)):
            raise ValueError("measurement error sequence must be finite")
        if np.max(np.abs(measurement_error_sequence[:, :, :3])) > (
            noise.position_measurement_bound + 1e-12
        ) or np.max(np.abs(measurement_error_sequence[:, :, 3:])) > (
            noise.velocity_measurement_bound + 1e-12
        ):
            raise ValueError("measurement error sequence exceeds declared noise bounds")
    if process_acceleration_sequence is not None:
        process_acceleration_sequence = np.asarray(
            process_acceleration_sequence, dtype=float
        )
        if process_acceleration_sequence.shape != (steps, count, 3):
            raise ValueError("process acceleration sequence must have shape (steps,N,3)")
        if not np.all(np.isfinite(process_acceleration_sequence)):
            raise ValueError("process acceleration sequence must be finite")
        if np.max(np.abs(process_acceleration_sequence)) > (
            noise.process_acceleration_bound + 1e-12
        ):
            raise ValueError("process acceleration sequence exceeds declared noise bounds")
    pair_count = len(safety_filter.pairs)
    obstacle_count = count * len(scenario.obstacles)

    states_log = np.zeros((steps, count, 6))
    measured_states_log = np.zeros((steps, count, 6))
    control_states_log = np.zeros((steps, count, 6))
    process_log = np.zeros((steps, count, 3))
    targets_log = np.zeros((steps, count, 3))
    integral_log = np.zeros((steps, count, 3))
    observation_size = (
        18
        + (5 if obstacle_context_enabled else 0)
        + (4 if compact_obstacle_context_enabled else 0)
        + (4 if safety_memory_enabled else 0)
    )
    observation_log = np.zeros((steps, count, observation_size))
    waypoint_log = np.zeros((steps, count), dtype=int)
    nominal_log = np.zeros((steps, count, 3))
    applied_log = np.zeros((steps, count, 3))
    physical_cost_log = np.zeros((steps, count))
    pairwise_log = np.zeros((steps, pair_count))
    obstacle_log = np.zeros((steps, obstacle_count))
    intervention = np.zeros(steps)
    intervention_vectors = np.zeros((steps, count, 3))
    solve_ms = np.zeros(steps)
    fallback = np.zeros(steps, dtype=bool)
    deadline = np.zeros(steps, dtype=bool)
    residual = np.full(steps, np.nan)
    circulation_active_log = np.zeros(steps, dtype=int)
    circulation_holding_log = np.zeros(steps, dtype=int)
    circulation_rejected_log = np.zeros(steps, dtype=int)
    pointwise_feasibility = np.full(steps, np.nan)
    successor_feasibility = np.full(steps, np.nan)
    certified_backup = np.zeros(steps, dtype=bool)
    terminal_backup_log = np.zeros(steps, dtype=bool)
    backup_available_log = np.zeros(steps, dtype=bool)
    mission_admitted_log = np.zeros(steps, dtype=bool)
    mission_plan_certified_log = np.zeros(steps, dtype=bool)
    mission_planning_timeout_log = np.zeros(steps, dtype=bool)
    backup_shifted_log = np.zeros(steps, dtype=bool)
    backup_build_ms_log = np.zeros(steps)
    backup_horizon_log = np.zeros(steps, dtype=int)
    candidate_plan_steps_log = np.zeros(steps, dtype=int)
    candidate_plan_reasons: list[str] = []
    yield_log = np.zeros((steps, count), dtype=bool)
    coordinated_prefix_reused_log = np.zeros(steps, dtype=bool)
    coordinated_cohort_log = np.full(steps, -1, dtype=int)
    coordinated_incremental_expansion_log = np.zeros(steps, dtype=int)
    coordinated_incremental_handoff_log = np.zeros(steps, dtype=bool)
    coordinated_measurement_reset_log = np.zeros(steps, dtype=bool)
    coordinated_measurement_reset_ms_log = np.zeros(steps)

    states = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    certified_velocity_bound = (
        robust_sampled_data_bounds.velocity_norm_bound
        if robust_sampled_data_bounds is not None
        else velocity_norm_bound
    )
    if certified_velocity_bound is not None:
        component_limit = certified_velocity_bound / np.sqrt(3.0)
        if np.max(np.abs(states[:, 3:])) > component_limit + 1e-12:
            raise ValueError(
                "initial velocity is outside the certified component envelope"
            )
    # Admissibility is defined by the physical safe set. The optional distance
    # buffer is a conservative online guard, not a reason to reject a state
    # that satisfies the declared physical h and psi_1 conditions.
    admissibility_filter = CentralizedHOCBFFilter(params, learning, scenario)
    pair_psi, obstacle_psi = admissibility_filter.extended_safe_set_values(states)
    extended_values = np.concatenate([pair_psi, obstacle_psi])
    if extended_values.size and np.min(extended_values) < -1e-10:
        raise ValueError(
            "initial state is outside the declared relative-degree-two HOCBF set"
        )
    integrals = np.zeros((count, 3))
    if initial_previous_actions is None:
        initial_actions = np.zeros((count, 3))
    else:
        initial_actions = np.asarray(initial_previous_actions, dtype=float).copy()
        if initial_actions.shape != (count, 3) or not np.all(np.isfinite(initial_actions)):
            raise ValueError("initial previous actions must be finite with shape (N,3)")
        for index, item in enumerate(params):
            if np.any(np.abs(initial_actions[index]) > item.acceleration_limit + 1e-12):
                raise ValueError("initial previous actions exceed acceleration limits")
    previous_nominal = initial_actions.copy()
    previous_applied = initial_actions.copy()
    previous_safety_intervention = np.zeros((count, 3))
    previous_constraint_residual = 0.0
    target_indices = np.zeros(count, dtype=int)
    released = scenario.start_delays <= 0.0
    yielding = False
    yield_completed = False
    yield_hold_position = np.zeros(3)
    target_sequences = [
        [waypoint.copy() for waypoint in scenario.waypoints[index]]
        + [scenario.goal_positions[index].copy()]
        for index in range(count)
    ]
    rng = np.random.default_rng(noise_seed)
    previous_control_states: Array | None = None
    terminal_mode = False
    backup_executor = None
    if backup_plan_enabled:
        from .wp2_backup_plan import (
            FiniteHorizonBackupExecutor,
            IncrementalCoordinatedHandoffBuilder,
            build_coordinated_backup_plan,
            build_finite_horizon_backup_plan,
            build_measurement_conditioned_suffix_tube_reset,
            build_nominal_admission_plan,
        )
    route_cohorts = (
        coordinated_route_cohorts(scenario)
        if coordinated_backup_enabled
        else ()
    )
    coordinated_cohort = 0
    coordinated_hold_positions = scenario.initial_positions.copy()
    coordinated_request_generation = 0
    coordinated_request_signature: tuple[object, ...] | None = None
    incremental_builder = None
    incremental_builder_started_sample = -1
    incremental_builder_source_step = -1
    incremental_builder_cohort = -1
    incremental_builder_waypoint_indices = target_indices.copy()
    coordinated_planner_attempt_records: list[CoordinatedPlannerAttempt] = []
    coordinated_startup_plan_ms = 0.0
    velocity_filter_decay = (
        float(np.exp(-learning.dt / velocity_filter_time_constant))
        if velocity_filter_time_constant > 0.0
        else 0.0
    )
    explorers = (
        [
            BandLimitedExplorer(
                learning,
                np.random.default_rng(int(exploration_seed) + 104729 * agent),
            )
            for agent in range(count)
        ]
        if exploration_seed is not None
        else None
    )

    for step in range(steps):
        time = step * learning.dt
        if measurement_error_sequence is None:
            measurement_error = np.zeros((count, 6))
            measurement_error[:, :3] = rng.uniform(
                -noise.position_measurement_bound,
                noise.position_measurement_bound,
                size=(count, 3),
            )
            measurement_error[:, 3:] = rng.uniform(
                -noise.velocity_measurement_bound,
                noise.velocity_measurement_bound,
                size=(count, 3),
            )
        else:
            measurement_error = measurement_error_sequence[step]
        measured_states = states + measurement_error
        control_states = measured_states.copy()
        if previous_control_states is not None and velocity_filter_time_constant > 0.0:
            control_states[:, 3:] = (
                velocity_filter_decay * previous_control_states[:, 3:]
                + (1.0 - velocity_filter_decay) * measured_states[:, 3:]
            )
        previous_control_states = control_states.copy()
        if (
            step == 0
            and robust_sampled_data_bounds is not None
            and robust_initial_admission
        ):
            h_lower, psi_lower, velocity_lower = (
                safety_filter.robust_initial_set_lower_bounds(control_states)
            )
            initial_lower = np.concatenate(
                [h_lower, psi_lower, velocity_lower.ravel()]
            )
            if initial_lower.size and np.min(initial_lower) < -1e-10:
                raise RobustAdmissionError(
                    "initial measurement is outside the robust certified set",
                    float(np.min(initial_lower)),
                )
        if process_acceleration_sequence is None:
            process_accelerations = rng.uniform(
                -noise.process_acceleration_bound,
                noise.process_acceleration_bound,
                size=(count, 3),
            )
        else:
            process_accelerations = process_acceleration_sequence[step]
        coordinated_active = np.ones(count, dtype=bool)
        if coordinated_backup_enabled:
            while coordinated_cohort < len(route_cohorts):
                cohort = route_cohorts[coordinated_cohort]
                cohort_errors = np.linalg.norm(
                    control_states[np.asarray(cohort), :3]
                    - scenario.goal_positions[np.asarray(cohort)],
                    axis=1,
                )
                if not np.all(cohort_errors <= 0.03):
                    break
                coordinated_hold_positions[np.asarray(cohort)] = (
                    scenario.goal_positions[np.asarray(cohort)]
                )
                coordinated_cohort += 1
            coordinated_active = np.zeros(count, dtype=bool)
            if coordinated_cohort < len(route_cohorts):
                coordinated_active[
                    np.asarray(route_cohorts[coordinated_cohort])
                ] = True
                coordinated_cohort_log[step] = coordinated_cohort
        if scenario.coordinated_yield and safety_enabled:
            displacement = control_states[0, :3] - control_states[1, :3]
            relative_velocity = control_states[0, 3:] - control_states[1, 3:]
            distance = float(np.linalg.norm(displacement))
            separating_rate = float(displacement @ relative_velocity)
            if (
                not yielding
                and not yield_completed
                and distance < scenario.yield_trigger_distance
                and separating_rate < 0.0
            ):
                yielding = True
                yield_hold_position = control_states[1, :3].copy()
                integrals[1].fill(0.0)
            elif (
                yielding
                and (
                    (
                        distance > scenario.yield_release_distance
                        and separating_rate > 0.0
                    )
                    or np.linalg.norm(
                        control_states[0, :3] - scenario.goal_positions[0]
                    )
                    < 0.10
                )
            ):
                yielding = False
                yield_completed = True
                integrals[1].fill(0.0)
        if yielding:
            yield_log[step, 1] = True
        nominal = np.zeros((count, 3))
        targets = np.zeros((count, 3))
        next_targets = np.zeros((count, 3))
        for agent in range(count):
            holding_for_priority = yielding and agent == 1
            if holding_for_priority:
                target = yield_hold_position
            elif time < scenario.start_delays[agent] and not (
                coordinated_backup_enabled and coordinated_active[agent]
            ):
                target = scenario.initial_positions[agent]
            else:
                if not released[agent]:
                    released[agent] = True
                    integrals[agent].fill(0.0)
                target = target_sequences[agent][target_indices[agent]]
            if (
                released[agent]
                and
                not holding_for_priority
                and
                target_indices[agent] < len(target_sequences[agent]) - 1
                and np.linalg.norm(control_states[agent, :3] - target)
                <= scenario.waypoint_tolerance
            ):
                target_indices[agent] += 1
                target = target_sequences[agent][target_indices[agent]]
                integrals[agent].fill(0.0)
            targets[agent] = target
            next_targets[agent] = target_sequences[agent][
                min(target_indices[agent] + 1, len(target_sequences[agent]) - 1)
            ]
            observation = local_learning_observation(
                control_states,
                target,
                integrals[agent],
                previous_applied[agent],
                agent,
                previous_safety_intervention[agent],
                previous_constraint_residual,
                safety_memory_enabled,
                scenario.obstacles,
                obstacle_context_enabled,
                compact_obstacle_context_enabled,
            )
            observation_log[step, agent] = observation
            if agent_actors is not None:
                raw = np.asarray(agent_actors[agent](observation), dtype=float)
            elif shared_actor is not None:
                raw = np.asarray(shared_actor(observation), dtype=float)
            else:
                raw = -gains[agent] @ observation[:12]
            if raw.shape != (3,) or not np.all(np.isfinite(raw)):
                raise ValueError("the shared actor must return one finite length-three action")
            if explorers is not None:
                raw = raw + explorers[agent].sample()
            nominal[agent], _ = project_action(
                raw, previous_nominal[agent], params[agent], learning
            )
        if coordinated_backup_enabled:
            for agent in range(count):
                if coordinated_active[agent]:
                    continue
                hold = coordinated_hold_positions[agent]
                targets[agent] = hold
                next_targets[agent] = hold
                integrals[agent].fill(0.0)
                equilibrium = (
                    -params[agent].wind_acceleration
                    / params[agent].control_effectiveness
                )
                raw = (
                    equilibrium
                    + 1.25 * (hold - control_states[agent, :3])
                    - 2.0 * control_states[agent, 3:]
                )
                nominal[agent], _ = project_action(
                    raw, previous_nominal[agent], params[agent], learning
                )
        previous_nominal = nominal.copy()
        if isinstance(safety_filter, CirculationEmbeddedHOCBFFilter):
            safety_filter.set_navigation_targets(targets)
        if coordinated_incremental_planner_enabled:
            request_signature = (
                coordinated_cohort,
                tuple(int(item) for item in target_indices),
                coordinated_active.tobytes(),
                targets.tobytes(),
                next_targets.tobytes(),
            )
            if request_signature != coordinated_request_signature:
                coordinated_request_generation += 1
                coordinated_request_signature = request_signature

        if coordinated_backup_enabled and backup_executor is None:
            assert robust_sampled_data_bounds is not None
            startup_started = perf_counter()
            stopping_startup_plan = build_finite_horizon_backup_plan(
                measured_states,
                previous_applied,
                scenario,
                params,
                robust_sampled_data_bounds,
                maximum_steps=300,
            )
            startup_plan = stopping_startup_plan
            if coordinated_incremental_planner_enabled:
                if not stopping_startup_plan.valid:
                    raise RobustAdmissionError(
                        "initial state has no finite-horizon stopping plan: "
                        + stopping_startup_plan.reason,
                        -np.inf,
                    )
                startup_plan = build_coordinated_backup_plan(
                    measured_states,
                    previous_applied,
                    stopping_startup_plan.action(0, measured_states),
                    targets,
                    coordinated_active,
                    scenario,
                    params,
                    robust_sampled_data_bounds,
                    mission_prefix_steps=coordinated_prefix_steps,
                    maximum_steps=300,
                    braking_gain=coordinated_braking_gain,
                    terminal_guidance_slack=(
                        coordinated_terminal_guidance_slack
                    ),
                    next_targets=next_targets,
                    switch_tolerance=planner_switch_tolerance,
                )
            coordinated_startup_plan_ms = 1000.0 * (
                perf_counter() - startup_started
            )
            if not startup_plan.valid:
                raise RobustAdmissionError(
                    "initial state has no pre-takeoff coordinated backup plan: "
                    + startup_plan.reason,
                    -np.inf,
                )
            backup_executor = FiniteHorizonBackupExecutor(
                startup_plan, params, robust_sampled_data_bounds
            )

        if safety_enabled:
            if coordinated_backup_enabled:
                applied = backup_executor.command(
                    measured_states, previous_applied
                )
                matrix, lower_rows, pair_h, obstacle_h = safety_filter.constraints(
                    control_states, previous_applied
                )
                plan_residual = matrix @ applied.ravel() - lower_rows
                diagnostics = CentralSafetyDiagnostics(
                    status="coordinated_retained_plan",
                    minimum_constraint_residual=float(np.min(plan_residual)),
                )
            elif (
                terminal_certificate is not None
                and (
                    terminal_mode
                    or hover_terminal_measured_membership(
                        control_states,
                        previous_applied,
                        terminal_certificate,
                        params,
                        robust_sampled_data_bounds,
                    )
                )
            ):
                terminal_mode = True
                applied = hover_terminal_backup_action(
                    control_states, terminal_certificate, params
                )
                lower, upper = safety_filter._dynamic_bounds(previous_applied)
                if np.any(applied.ravel() < lower - 1e-9) or np.any(
                    applied.ravel() > upper + 1e-9
                ):
                    raise RuntimeError(
                        "certified terminal controller violated its action/rate box"
                    )
                matrix, lower_rows, pair_h, obstacle_h = safety_filter.constraints(
                    control_states, previous_applied
                )
                terminal_residual = matrix @ applied.ravel() - lower_rows
                diagnostics = CentralSafetyDiagnostics(
                    status="terminal_hover_backup",
                    minimum_constraint_residual=float(np.min(terminal_residual)),
                )
            else:
                applied, diagnostics, pair_h, obstacle_h = safety_filter.filter(
                    control_states, nominal, previous_applied
                )
            if (
                step == 0
                and not coordinated_backup_enabled
                and robust_sampled_data_bounds is not None
                and robust_initial_admission
                and diagnostics.pointwise_feasibility_margin
                < -learning.qp_feasibility_tolerance
            ):
                raise RobustAdmissionError(
                    "initial augmented input polytope is infeasible",
                    diagnostics.pointwise_feasibility_margin,
                )
            if (
                step == 0
                and not coordinated_backup_enabled
                and successor_feasibility_enabled
                and robust_initial_admission
                and (
                    not np.isfinite(diagnostics.successor_feasibility_margin)
                    or diagnostics.successor_feasibility_margin
                    < -learning.qp_feasibility_tolerance
                )
            ):
                raise RobustAdmissionError(
                    "initial state is outside the one-step predecessor set",
                    diagnostics.successor_feasibility_margin,
                )
        else:
            applied = nominal.copy()
            matrix, lower, pair_h, obstacle_h = safety_filter.constraints(
                control_states, previous_applied
            )
            current_residual = matrix @ applied.ravel() - lower
            diagnostics = CentralSafetyDiagnostics(
                status="disabled",
                minimum_constraint_residual=float(np.min(current_residual)),
            )

        backup_terminal_phase = False
        if backup_plan_enabled:
            assert robust_sampled_data_bounds is not None
            if backup_executor is None:
                startup_plan = build_finite_horizon_backup_plan(
                    measured_states,
                    previous_applied,
                    scenario,
                    params,
                    robust_sampled_data_bounds,
                    maximum_steps=300,
                )
                if not startup_plan.valid:
                    raise RobustAdmissionError(
                        "initial state has no finite-horizon backup plan: "
                        + startup_plan.reason,
                        -np.inf,
                    )
                backup_executor = FiniteHorizonBackupExecutor(
                    startup_plan, params, robust_sampled_data_bounds
                )

            reuse_coordinated_prefix = bool(
                coordinated_backup_enabled
                and backup_executor.step_index
                < backup_executor.plan.mission_prefix_steps
            )
            candidate_action = (
                backup_executor.command(measured_states, previous_applied)
                if coordinated_backup_enabled
                else applied.copy()
            )
            build_candidate = bool(
                not coordinated_incremental_planner_enabled
                and
                not reuse_coordinated_prefix
                and (
                    not coordinated_backup_enabled
                    or np.any(coordinated_active)
                )
            )
            plan_ms = 0.0
            candidate_plan = None
            incremental_installed = False
            incremental_status = ""
            if coordinated_incremental_planner_enabled:
                assert coordinated_backup_enabled
                if incremental_builder is not None:
                    source_changed = bool(
                        incremental_builder.source_plan is not backup_executor.plan
                    )
                    handoff_missed = bool(
                        backup_executor.step_index
                        > incremental_builder.handoff_step
                    )
                    request_changed = bool(
                        not incremental_builder.matches(
                        targets,
                        coordinated_active,
                        coordinated_request_generation,
                        next_targets=next_targets,
                    )
                    )
                    if source_changed or handoff_missed or request_changed:
                        if source_changed:
                            stale_reason = "source backup plan changed"
                        elif handoff_missed:
                            stale_reason = "aligned handoff window missed"
                        else:
                            stale_reason = "coordinated route request changed"
                        coordinated_planner_attempt_records.append(
                            _coordinated_attempt_record(
                                incremental_builder.source_plan,
                                started_sample=incremental_builder_started_sample,
                                completed_sample=step,
                                cohort_index=incremental_builder_cohort,
                                active_agents=incremental_builder.active_agents,
                                waypoint_indices=(
                                    incremental_builder_waypoint_indices
                                ),
                                source_step=incremental_builder_source_step,
                                handoff_step=incremental_builder.handoff_step,
                                expansions=incremental_builder.total_expansions,
                                outcome=(
                                    "late" if handoff_missed else "stale"
                                ),
                                reason=stale_reason,
                                targets=incremental_builder.targets,
                                scenario=scenario,
                            )
                        )
                        incremental_status = (
                            "incremental candidate discarded: " + stale_reason
                        )
                        incremental_builder = None
                if incremental_builder is None and np.any(coordinated_active):
                    handoff_step = min(
                        backup_executor.step_index + coordinated_handoff_lead_steps,
                        backup_executor.plan.horizon_steps - 1,
                    )
                    if handoff_step > backup_executor.step_index:
                        incremental_builder = IncrementalCoordinatedHandoffBuilder(
                            backup_executor.plan,
                            handoff_step,
                            targets,
                            coordinated_active,
                            coordinated_request_generation,
                            scenario,
                            params,
                            robust_sampled_data_bounds,
                            next_targets=next_targets,
                            switch_tolerance=planner_switch_tolerance,
                            mission_prefix_steps=coordinated_prefix_steps,
                            maximum_steps=300,
                            expansion_quota=coordinated_planner_expansion_quota,
                            braking_gain=coordinated_braking_gain,
                            terminal_guidance_slack=(
                                coordinated_terminal_guidance_slack
                            ),
                        )
                        incremental_builder_started_sample = step
                        incremental_builder_source_step = backup_executor.step_index
                        incremental_builder_cohort = coordinated_cohort
                        incremental_builder_waypoint_indices = target_indices.copy()
                        incremental_status = "incremental candidate started"
                    elif not incremental_status:
                        incremental_status = (
                            "no future aligned handoff window at "
                            f"source_step={backup_executor.step_index}, "
                            f"horizon={backup_executor.plan.horizon_steps}"
                        )
                if incremental_builder is not None:
                    incremental_builder.advance()
                    plan_ms = incremental_builder.last_advance_ms
                    coordinated_incremental_expansion_log[step] = (
                        incremental_builder.last_advance_expansions
                    )
                    candidate_plan_steps_log[step] = (
                        incremental_builder.total_expansions
                    )
                    if incremental_builder.complete:
                        mission_plan_certified_log[step] = incremental_builder.valid
                        candidate_plan_steps_log[step] = (
                            incremental_builder.handoff.replacement_plan.horizon_steps
                        )
                        if not incremental_builder.valid:
                            invalid_reason = incremental_builder.reason
                            coordinated_planner_attempt_records.append(
                                _coordinated_attempt_record(
                                    incremental_builder.source_plan,
                                    started_sample=incremental_builder_started_sample,
                                    completed_sample=step,
                                    cohort_index=incremental_builder_cohort,
                                    active_agents=incremental_builder.active_agents,
                                    waypoint_indices=(
                                        incremental_builder_waypoint_indices
                                    ),
                                    source_step=incremental_builder_source_step,
                                    handoff_step=incremental_builder.handoff_step,
                                    expansions=incremental_builder.total_expansions,
                                    outcome="invalid",
                                    reason=invalid_reason,
                                    targets=incremental_builder.targets,
                                    scenario=scenario,
                                )
                            )
                            incremental_status = (
                                "incremental candidate invalid at "
                                f"source_step={backup_executor.step_index}, "
                                f"handoff_step={incremental_builder.handoff_step}: "
                                + invalid_reason
                            )
                            if (
                                coordinated_measurement_tube_reset_enabled
                                and invalid_reason
                                == "backup tube violates obstacle clearance"
                            ):
                                reset_started = perf_counter()
                                reset_source_plan = backup_executor.plan
                                reset_source_step = backup_executor.step_index
                                try:
                                    reset = build_measurement_conditioned_suffix_tube_reset(
                                        backup_executor.plan,
                                        backup_executor.step_index,
                                        measured_states,
                                        previous_applied,
                                        scenario,
                                        params,
                                        robust_sampled_data_bounds,
                                    )
                                    reset_ms = 1000.0 * (
                                        perf_counter() - reset_started
                                    )
                                    coordinated_measurement_reset_ms_log[step] = (
                                        reset_ms
                                    )
                                    plan_ms += reset_ms
                                    reset_ready = bool(
                                        reset.valid
                                        and diagnostics.solve_time_ms + plan_ms
                                        <= learning.qp_deadline_ms
                                    )
                                    reset_installed = bool(
                                        reset_ready
                                        and backup_executor.try_install_measurement_reset(
                                            reset,
                                            measured_states,
                                            previous_applied,
                                        )
                                    )
                                    coordinated_measurement_reset_log[step] = (
                                        reset_installed
                                    )
                                    coordinated_planner_attempt_records.append(
                                        _coordinated_attempt_record(
                                            reset_source_plan,
                                            started_sample=step,
                                            completed_sample=step,
                                            cohort_index=coordinated_cohort,
                                            active_agents=coordinated_active,
                                            waypoint_indices=target_indices,
                                            source_step=reset_source_step,
                                            handoff_step=reset_source_step,
                                            expansions=0,
                                            outcome=(
                                                "suffix_reset_installed"
                                                if reset_installed
                                                else "suffix_reset_rejected"
                                            ),
                                            reason=reset.replacement_plan.reason,
                                            targets=targets,
                                            scenario=scenario,
                                        )
                                    )
                                    if reset_installed:
                                        mission_plan_certified_log[step] = True
                                        candidate_plan_steps_log[step] = (
                                            reset.replacement_plan.horizon_steps
                                        )
                                        incremental_status += (
                                            "; measurement-conditioned tube reset installed"
                                        )
                                    else:
                                        incremental_status += (
                                            "; measurement-conditioned tube reset rejected: "
                                            + reset.replacement_plan.reason
                                        )
                                except ValueError as error:
                                    coordinated_measurement_reset_ms_log[step] = (
                                        1000.0 * (perf_counter() - reset_started)
                                    )
                                    plan_ms += coordinated_measurement_reset_ms_log[step]
                                    incremental_status += (
                                        "; measurement-conditioned tube reset invalid: "
                                        + str(error)
                                    )
                                    coordinated_planner_attempt_records.append(
                                        _coordinated_attempt_record(
                                            reset_source_plan,
                                            started_sample=step,
                                            completed_sample=step,
                                            cohort_index=coordinated_cohort,
                                            active_agents=coordinated_active,
                                            waypoint_indices=target_indices,
                                            source_step=reset_source_step,
                                            handoff_step=reset_source_step,
                                            expansions=0,
                                            outcome="suffix_reset_invalid",
                                            reason=str(error),
                                            targets=targets,
                                            scenario=scenario,
                                        )
                                    )
                            incremental_builder = None
                        elif (
                            backup_executor.step_index
                            == incremental_builder.handoff_step
                        ):
                            incremental_installed = incremental_builder.try_install(
                                backup_executor,
                                targets,
                                coordinated_active,
                                coordinated_request_generation,
                                next_targets=next_targets,
                            )
                            coordinated_planner_attempt_records.append(
                                _coordinated_attempt_record(
                                    incremental_builder.source_plan,
                                    started_sample=incremental_builder_started_sample,
                                    completed_sample=step,
                                    cohort_index=incremental_builder_cohort,
                                    active_agents=incremental_builder.active_agents,
                                    waypoint_indices=(
                                        incremental_builder_waypoint_indices
                                    ),
                                    source_step=incremental_builder_source_step,
                                    handoff_step=incremental_builder.handoff_step,
                                    expansions=incremental_builder.total_expansions,
                                    outcome=(
                                        "installed"
                                        if incremental_installed
                                        else "handoff_rejected"
                                    ),
                                    reason=(
                                        "certified aligned handoff installed"
                                        if incremental_installed
                                        else "executor rejected aligned handoff"
                                    ),
                                    targets=incremental_builder.targets,
                                    scenario=scenario,
                                )
                            )
                            incremental_status = (
                                "incremental aligned handoff installed"
                                if incremental_installed
                                else "incremental aligned handoff rejected"
                            )
                            coordinated_incremental_handoff_log[step] = (
                                incremental_installed
                            )
                            incremental_builder = None
                        else:
                            incremental_status = (
                                "incremental candidate certified; awaiting handoff"
                            )
                    else:
                        incremental_status = (
                            "incremental construction incomplete: "
                            f"{incremental_builder.total_expansions} expansions"
                        )
                candidate_plan_reasons.append(incremental_status)
                reuse_coordinated_prefix = bool(
                    backup_executor.step_index
                    < backup_executor.plan.mission_prefix_steps
                )
            elif build_candidate:
                remaining_budget_ms = max(
                    0.0,
                    learning.qp_deadline_ms - diagnostics.solve_time_ms - 3.0,
                )
                plan_started = perf_counter()
                if coordinated_backup_enabled:
                    candidate_plan = build_coordinated_backup_plan(
                        measured_states,
                        previous_applied,
                        candidate_action,
                        targets,
                        coordinated_active,
                        scenario,
                        params,
                        robust_sampled_data_bounds,
                        mission_prefix_steps=coordinated_prefix_steps,
                        maximum_steps=300,
                        braking_gain=coordinated_braking_gain,
                        terminal_guidance_slack=(
                            coordinated_terminal_guidance_slack
                        ),
                        computation_budget_ms=remaining_budget_ms,
                    )
                else:
                    candidate_plan = build_nominal_admission_plan(
                        measured_states,
                        previous_applied,
                        candidate_action,
                        scenario,
                        params,
                        robust_sampled_data_bounds,
                        maximum_steps=300,
                        braking_gain=3.0,
                        computation_budget_ms=remaining_budget_ms,
                    )
                plan_ms = 1000.0 * (perf_counter() - plan_started)
                mission_plan_certified_log[step] = candidate_plan.valid
                mission_planning_timeout_log[step] = (
                    candidate_plan.reason == "planning deadline exceeded"
                )
                candidate_plan_steps_log[step] = candidate_plan.horizon_steps
                candidate_plan_reasons.append(candidate_plan.reason)
            elif reuse_coordinated_prefix:
                mission_plan_certified_log[step] = True
                candidate_plan_reasons.append("certified coordinated prefix reuse")
            else:
                candidate_plan_reasons.append("all coordinated cohorts complete")
            total_solve_ms = diagnostics.solve_time_ms + plan_ms
            candidate_ready = bool(
                candidate_plan is not None
                and candidate_plan.valid
                and total_solve_ms <= learning.qp_deadline_ms
            )
            if incremental_installed:
                applied = backup_executor.command(
                    measured_states, previous_applied
                )
                mission_admitted_log[step] = True
                coordinated_prefix_reused_log[step] = True
                diagnostics.status = "coordinated_incremental_handoff_installed"
            elif reuse_coordinated_prefix:
                applied = backup_executor.command(
                    measured_states, previous_applied
                )
                mission_admitted_log[step] = True
                coordinated_prefix_reused_log[step] = True
                diagnostics.status = "coordinated_certified_prefix_reuse"
            elif candidate_ready:
                assert candidate_plan is not None
                replacement_executor = FiniteHorizonBackupExecutor(
                    candidate_plan, params, robust_sampled_data_bounds
                )
                admitted_action = replacement_executor.command(
                    measured_states, previous_applied
                )
                if not np.allclose(
                    admitted_action,
                    candidate_action,
                    rtol=0.0,
                    atol=1e-10,
                ):
                    raise RuntimeError(
                        "admission plan does not reproduce its mission command"
                    )
                backup_executor = replacement_executor
                applied = admitted_action
                mission_admitted_log[step] = True
                diagnostics.status += (
                    "_coordinated_prefix_admitted"
                    if coordinated_backup_enabled
                    else "_finite_horizon_admitted"
                )
            else:
                applied = backup_executor.command(
                    measured_states, previous_applied
                )
                backup_shifted_log[step] = True
                diagnostics.status = (
                    "finite_horizon_backup_shift_deadline"
                    if mission_planning_timeout_log[step]
                    or (candidate_plan is not None and candidate_plan.valid)
                    else "finite_horizon_backup_shift_inadmissible"
                )
                diagnostics.certified_backup_used = True
            matrix, lower_rows, pair_h, obstacle_h = (
                safety_filter.constraints(
                    control_states, previous_applied
                )
            )
            backup_residual = matrix @ applied.ravel() - lower_rows
            diagnostics.minimum_constraint_residual = float(
                np.min(backup_residual)
            )
            scale = np.tile(learning.action_scale, count)
            diagnostics.intervention_norm_normalized = float(
                np.linalg.norm(
                    (applied.ravel() - nominal.ravel()) / scale
                )
            )
            diagnostics.solve_time_ms = total_solve_ms
            diagnostics.deadline_missed = (
                total_solve_ms > learning.qp_deadline_ms
            )
            backup_available_log[step] = True
            backup_horizon_log[step] = backup_executor.remaining_transit_steps
            backup_build_ms_log[step] = plan_ms
            backup_terminal_phase = backup_executor.phase == "terminal"
            backup_executor.shift()
            if coordinated_backup_enabled:
                assert isinstance(safety_filter, SuccessorFeasibleHOCBFFilter)
                safety_filter.discard_internal_backup()

        true_pair_h, true_obstacle_h = safety_filter.barrier_values(
            states, buffered=False
        )
        states_log[step] = states
        measured_states_log[step] = measured_states
        control_states_log[step] = control_states
        process_log[step] = process_accelerations
        targets_log[step] = targets
        integral_log[step] = integrals
        waypoint_log[step] = target_indices
        nominal_log[step] = nominal
        applied_log[step] = applied
        current_intervention = applied - nominal
        intervention_vectors[step] = current_intervention
        for agent in range(count):
            physical_cost_log[step, agent] = physical_running_cost(
                observation_log[step, agent, :12], applied[agent], learning
            )
        pairwise_log[step] = true_pair_h
        obstacle_log[step] = true_obstacle_h
        intervention[step] = diagnostics.intervention_norm_normalized
        solve_ms[step] = diagnostics.solve_time_ms
        fallback[step] = diagnostics.fallback_used
        deadline[step] = diagnostics.deadline_missed
        residual[step] = diagnostics.minimum_constraint_residual
        circulation_active_log[step] = diagnostics.circulation_active_agents
        circulation_holding_log[step] = diagnostics.circulation_holding_agents
        circulation_rejected_log[step] = diagnostics.circulation_rejected_agents
        pointwise_feasibility[step] = diagnostics.pointwise_feasibility_margin
        successor_feasibility[step] = diagnostics.successor_feasibility_margin
        certified_backup[step] = diagnostics.certified_backup_used
        terminal_backup_log[step] = terminal_mode or backup_terminal_phase

        position_errors = control_states[:, :3] - targets
        previous_applied = applied.copy()
        previous_safety_intervention = current_intervention.copy()
        previous_constraint_residual = (
            float(diagnostics.minimum_constraint_residual)
            if np.isfinite(diagnostics.minimum_constraint_residual)
            else 0.0
        )
        for agent in range(count):
            states[agent] = _rk4_step_with_process_acceleration(
                states[agent],
                applied[agent],
                learning.dt,
                params[agent],
                process_accelerations[agent],
            )
        integrals = np.clip(
            integrals + learning.dt * position_errors,
            -learning.integral_error_limit,
            learning.integral_error_limit,
        )
        if not np.all(np.isfinite(states)):
            raise FloatingPointError(f"non-finite multi-UAV state at step {step}")

    if incremental_builder is not None:
        coordinated_planner_attempt_records.append(
            _coordinated_attempt_record(
                incremental_builder.source_plan,
                started_sample=incremental_builder_started_sample,
                completed_sample=steps - 1,
                cohort_index=incremental_builder_cohort,
                active_agents=incremental_builder.active_agents,
                waypoint_indices=incremental_builder_waypoint_indices,
                source_step=incremental_builder_source_step,
                handoff_step=incremental_builder.handoff_step,
                expansions=incremental_builder.total_expansions,
                outcome="unfinished",
                reason="simulation ended before construction completed",
                targets=incremental_builder.targets,
                scenario=scenario,
            )
        )

    return MultiUAVResult(
        states=states_log,
        measured_states=measured_states_log,
        control_states=control_states_log,
        process_accelerations=process_log,
        targets=targets_log,
        integral_errors=integral_log,
        local_observations=observation_log,
        waypoint_indices=waypoint_log,
        actions_nominal=nominal_log,
        actions_applied=applied_log,
        physical_costs=physical_cost_log,
        pairwise_barriers=pairwise_log,
        obstacle_barriers=obstacle_log,
        safety_intervention=intervention,
        safety_intervention_vectors=intervention_vectors,
        safety_solve_ms=solve_ms,
        safety_fallback=fallback,
        safety_deadline_miss=deadline,
        safety_constraint_residual=residual,
        circulation_active_agents=circulation_active_log,
        circulation_holding_agents=circulation_holding_log,
        circulation_rejected_agents=circulation_rejected_log,
        pointwise_feasibility_margin=pointwise_feasibility,
        successor_feasibility_margin=successor_feasibility,
        certified_backup_used=certified_backup,
        terminal_backup_active=terminal_backup_log,
        backup_plan_available=backup_available_log,
        mission_action_admitted=mission_admitted_log,
        mission_action_plan_certified=mission_plan_certified_log,
        mission_action_planning_timeout=mission_planning_timeout_log,
        backup_plan_shifted=backup_shifted_log,
        backup_plan_build_ms=backup_build_ms_log,
        backup_plan_horizon_steps=backup_horizon_log,
        mission_candidate_plan_steps=candidate_plan_steps_log,
        mission_candidate_plan_reasons=tuple(candidate_plan_reasons),
        coordinated_yield=yield_log,
        coordinated_prefix_reused=coordinated_prefix_reused_log,
        coordinated_cohort_index=coordinated_cohort_log,
        coordinated_incremental_expansions=coordinated_incremental_expansion_log,
        coordinated_incremental_handoff_installed=(
            coordinated_incremental_handoff_log
        ),
        coordinated_measurement_tube_reset_installed=(
            coordinated_measurement_reset_log
        ),
        coordinated_measurement_tube_reset_ms=(
            coordinated_measurement_reset_ms_log
        ),
        coordinated_startup_plan_ms=coordinated_startup_plan_ms,
        coordinated_planner_attempts=tuple(
            coordinated_planner_attempt_records
        ),
        initial_previous_actions=initial_actions,
        scenario=scenario,
        params=tuple(params),
        learning=learning,
        noise=noise,
        safety_distance_buffer=float(safety_distance_buffer),
        velocity_filter_time_constant=float(velocity_filter_time_constant),
        safety_memory_enabled=bool(safety_memory_enabled),
        obstacle_context_enabled=bool(obstacle_context_enabled),
        compact_obstacle_context_enabled=bool(compact_obstacle_context_enabled),
        safety_enabled=safety_enabled,
        robust_sampled_data_bounds=robust_sampled_data_bounds,
        velocity_norm_bound=certified_velocity_bound,
        robust_initial_admission=bool(robust_initial_admission),
        feasibility_reserve_fraction=float(feasibility_reserve_fraction),
        feasibility_reserve_cap=float(feasibility_reserve_cap),
        successor_feasibility_enabled=bool(successor_feasibility_enabled),
        terminal_hover_backup_enabled=bool(terminal_hover_backup_enabled),
        finite_horizon_backup_enabled=bool(finite_horizon_backup_enabled),
        coordinated_backup_enabled=bool(coordinated_backup_enabled),
        coordinated_incremental_planner_enabled=bool(
            coordinated_incremental_planner_enabled
        ),
        coordinated_measurement_tube_reset_enabled=bool(
            coordinated_measurement_tube_reset_enabled
        ),
    )


def analyze_multi_uav(result: MultiUAVResult) -> dict[str, float]:
    position_errors = np.linalg.norm(
        result.states[:, :, :3] - result.scenario.goal_positions[None, :, :], axis=2
    )
    final_errors = position_errors[-1]
    velocities = np.linalg.norm(result.states[:, :, 3:], axis=2)
    tail_steps = max(1, min(result.states.shape[0], int(round(3.0 / result.learning.dt))))
    incomplete = final_errors > 0.05
    deadlocked = bool(np.any(incomplete) and np.mean(velocities[-tail_steps:]) < 0.05)
    finite_residual = result.safety_constraint_residual[
        np.isfinite(result.safety_constraint_residual)
    ]
    finite_feasibility = result.pointwise_feasibility_margin[
        np.isfinite(result.pointwise_feasibility_margin)
    ]
    finite_successor_feasibility = result.successor_feasibility_margin[
        np.isfinite(result.successor_feasibility_margin)
    ]
    minimum_obstacle_h = (
        float(np.min(result.obstacle_barriers))
        if result.obstacle_barriers.size
        else np.nan
    )
    measurement_error = result.measured_states - result.states
    estimation_error = result.control_states - result.states
    completion_indices = np.flatnonzero(np.all(position_errors <= 0.05, axis=1))
    completion_time = (
        float(completion_indices[0] * result.learning.dt)
        if completion_indices.size
        else np.nan
    )
    acceleration_limits = np.vstack([item.acceleration_limit for item in result.params])
    rate_limits = np.vstack(
        [item.acceleration_rate_limit for item in result.params]
    )
    action_limit_ratio = np.abs(result.actions_applied) / acceleration_limits[None, :, :]
    action_changes = np.diff(
        np.concatenate(
            [result.initial_previous_actions[None, :, :], result.actions_applied],
            axis=0,
        ),
        axis=0,
    )
    slew_ratio = np.abs(action_changes) / (
        result.learning.dt * rate_limits[None, :, :]
    )
    return {
        "minimum_pairwise_h": float(np.min(result.pairwise_barriers)),
        "minimum_pairwise_distance": float(
            np.sqrt(np.min(result.pairwise_barriers) + result.scenario.minimum_separation**2)
        ),
        "minimum_obstacle_h": minimum_obstacle_h,
        "pairwise_violation_fraction": float(
            np.mean(np.any(result.pairwise_barriers < 0.0, axis=1))
        ),
        "obstacle_violation_fraction": float(
            np.mean(np.any(result.obstacle_barriers < 0.0, axis=1))
        )
        if result.obstacle_barriers.size
        else 0.0,
        "maximum_final_position_error": float(np.max(final_errors)),
        "all_goals_reached_5cm": float(np.all(final_errors <= 0.05)),
        "completion_time_seconds": completion_time,
        "all_waypoints_completed": float(
            np.all(
                result.waypoint_indices[-1]
                == np.asarray([len(item) for item in result.scenario.waypoints])
            )
        ),
        "deadlock_detected": float(deadlocked),
        "filter_intervention_fraction": float(
            np.mean(result.safety_intervention > 1e-9)
        ),
        "coordinated_yield_fraction": float(np.mean(result.coordinated_yield)),
        "minimum_hocbf_constraint_residual": float(np.min(finite_residual))
        if finite_residual.size
        else np.nan,
        "circulation_active_fraction": float(
            np.mean(result.circulation_active_agents > 0)
        ),
        "circulation_mean_active_agents": float(
            np.mean(result.circulation_active_agents)
        ),
        "circulation_holding_fraction": float(
            np.mean(result.circulation_holding_agents > 0)
        ),
        "circulation_rejection_fraction": float(
            np.mean(result.circulation_rejected_agents > 0)
        ),
        "circulation_mean_rejected_agents": float(
            np.mean(result.circulation_rejected_agents)
        ),
        "minimum_pointwise_feasibility_margin": float(np.min(finite_feasibility))
        if finite_feasibility.size
        else np.nan,
        "minimum_successor_feasibility_margin": float(
            np.min(finite_successor_feasibility)
        )
        if finite_successor_feasibility.size
        else np.nan,
        "certified_backup_fraction": float(
            np.mean(result.certified_backup_used)
        ),
        "terminal_backup_fraction": float(
            np.mean(result.terminal_backup_active)
        ),
        "backup_plan_availability_fraction": float(
            np.mean(result.backup_plan_available)
        ),
        "mission_action_admission_fraction": float(
            np.mean(result.mission_action_admitted)
        ),
        "mission_action_plan_certification_fraction": float(
            np.mean(result.mission_action_plan_certified)
        ),
        "mission_action_planning_timeout_fraction": float(
            np.mean(result.mission_action_planning_timeout)
        ),
        "backup_plan_shift_fraction": float(
            np.mean(result.backup_plan_shifted)
        ),
        "backup_plan_build_p99_ms": float(
            np.quantile(result.backup_plan_build_ms, 0.99)
        ),
        "backup_plan_build_max_ms": float(
            np.max(result.backup_plan_build_ms)
        ),
        "backup_plan_build_fraction": float(
            np.mean(result.backup_plan_build_ms > 0.0)
        ),
        "coordinated_prefix_reuse_fraction": float(
            np.mean(result.coordinated_prefix_reused)
        ),
        "coordinated_cohort_transition_count": float(
            np.sum(
                np.diff(result.coordinated_cohort_index) > 0
            )
        ),
        "coordinated_incremental_expansion_max": float(
            np.max(result.coordinated_incremental_expansions)
        ),
        "coordinated_incremental_expansion_fraction": float(
            np.mean(result.coordinated_incremental_expansions > 0)
        ),
        "coordinated_incremental_handoff_count": float(
            np.sum(result.coordinated_incremental_handoff_installed)
        ),
        "coordinated_measurement_tube_reset_count": float(
            np.sum(result.coordinated_measurement_tube_reset_installed)
        ),
        "coordinated_measurement_tube_reset_attempt_fraction": float(
            np.mean(result.coordinated_measurement_tube_reset_ms > 0.0)
        ),
        "coordinated_measurement_tube_reset_p99_ms": float(
            np.quantile(result.coordinated_measurement_tube_reset_ms, 0.99)
        ),
        "coordinated_measurement_tube_reset_max_ms": float(
            np.max(result.coordinated_measurement_tube_reset_ms)
        ),
        "coordinated_startup_plan_ms": float(result.coordinated_startup_plan_ms),
        "maximum_backup_plan_horizon_steps": float(
            np.max(result.backup_plan_horizon_steps)
        ),
        "maximum_mission_candidate_plan_steps": float(
            np.max(result.mission_candidate_plan_steps)
        ),
        "safety_p99_solve_ms": float(np.quantile(result.safety_solve_ms, 0.99)),
        "safety_max_solve_ms": float(np.max(result.safety_solve_ms)),
        "safety_fallback_fraction": float(np.mean(result.safety_fallback)),
        "safety_deadline_miss_fraction": float(
            np.mean(result.safety_deadline_miss)
        ),
        "maximum_position_measurement_error": float(
            np.max(np.abs(measurement_error[:, :, :3]))
        ),
        "maximum_velocity_measurement_error": float(
            np.max(np.abs(measurement_error[:, :, 3:]))
        ),
        "maximum_velocity_estimation_error": float(
            np.max(np.abs(estimation_error[:, :, 3:]))
        ),
        "maximum_process_acceleration": float(
            np.max(np.abs(result.process_accelerations))
        ),
        "maximum_speed_mps": float(np.max(velocities)),
        "maximum_velocity_component_mps": float(
            np.max(np.abs(result.states[:, :, 3:]))
        ),
        "maximum_action_limit_ratio": float(np.max(action_limit_ratio)),
        "maximum_action_slew_ratio": float(np.max(slew_ratio)),
        "integral_physical_cost": float(
            np.sum(result.physical_costs) * result.learning.dt
        ),
        "mean_intervention_norm": float(np.mean(result.safety_intervention)),
    }


def assess_rate_aware_admissibility(
    scenario: MultiUAVScenario,
    *,
    params: Sequence[UAVParams] | None = None,
    learning: LearningParams | None = None,
    noise: MultiUAVNoise | None = None,
    noise_seed: int = 0,
    safety_distance_buffer: float = 0.0,
    velocity_filter_time_constant: float = 0.0,
    duration: float = 1.0,
) -> RateAwareAdmissibilityResult:
    """Qualify startup feasibility under hard HOCBF, action, and slew bounds.

    This safety-only preflight uses frozen LQI and never inspects a learned
    policy or task cost.  It complements the analytic h/psi_1 initial check
    with the declared sampled-data actuator and sensing dynamics.
    """

    result = simulate_multi_uav(
        scenario,
        duration=duration,
        safety_enabled=True,
        params=params,
        learning=learning,
        noise=noise,
        noise_seed=noise_seed,
        safety_distance_buffer=safety_distance_buffer,
        velocity_filter_time_constant=velocity_filter_time_constant,
    )
    fallback_steps = int(np.sum(result.safety_fallback))
    deadline_steps = int(np.sum(result.safety_deadline_miss))
    violation_mask = np.any(result.pairwise_barriers < -1e-6, axis=1)
    if result.obstacle_barriers.size:
        violation_mask |= np.any(result.obstacle_barriers < -1e-6, axis=1)
    violation_steps = int(np.sum(violation_mask))
    finite = result.safety_constraint_residual[
        np.isfinite(result.safety_constraint_residual)
    ]
    minimum_residual = float(np.min(finite)) if finite.size else np.nan
    if violation_steps:
        reason = "true_safety_violation"
    elif fallback_steps:
        reason = "hard_constraint_or_slew_infeasible"
    elif deadline_steps:
        reason = "control_deadline_missed"
    elif finite.size and minimum_residual < -result.learning.qp_feasibility_tolerance:
        reason = "negative_hocbf_residual"
    else:
        reason = "admitted"
    return RateAwareAdmissibilityResult(
        admitted=reason == "admitted",
        reason=reason,
        duration=float(duration),
        fallback_steps=fallback_steps,
        deadline_miss_steps=deadline_steps,
        true_violation_steps=violation_steps,
        minimum_constraint_residual=minimum_residual,
    )
