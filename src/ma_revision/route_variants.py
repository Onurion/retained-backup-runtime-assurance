"""Controlled variants of a route contract, for measuring route dependence.

Analysis.pdf action 12 asks how much of the architecture's progress is supplied
by the route contract rather than produced online. That question is only
answerable by varying the contract in predefined ways and reporting what happens,
including when it gets worse.

Design
------
**One factor at a time from the baseline contract.** A full factorial over five
factors would be a hundred settings of largely redundant scenarios, which the
assessment explicitly warns against; a one-factor-at-a-time sweep isolates each
lever and stays interpretable.

Every variant is constructed by building a new ``MultiUAVScenario`` from the
frozen generator's output. The frozen package is not modified.

Factors
-------
``clearance``
    Obstacle inflation used when generating waypoints: the legacy point-mass
    construction, and 0.15 / 0.25 / 0.35 m of vehicle-inflated route clearance.
    Only the families whose generator accepts the parameter can vary this.
``cohorts``
    The partition that decides which vehicles move together: the contract's own
    partition, all singletons (maximally sequential), and one cohort containing
    the whole team (maximally simultaneous).
``priority``
    The order in which cohorts engage, carried by the start delays: the
    contract's order, its reverse, and a uniform zero delay that removes the
    staggering entirely.
``waypoints``
    Route resolution: the contract's waypoints, a coarsened route keeping only
    the first waypoint per vehicle, and a **route-free** variant supplying only
    goals and the map. The last is the route-minimal stress test.

The route-free variant is the important one: it asks what the architecture does
when the contract supplies nothing but goals.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np


#: Settings evaluated, in reporting order. ``requires_clearance_parameter`` marks
#: the ones only meaningful for generators that accept a route clearance.
SETTINGS: tuple[dict[str, Any], ...] = (
    {
        "id": "baseline",
        "factor": "baseline",
        "label": "Contract as generated (0.25 m route clearance)",
        "clearance": 0.25,
        "requires_clearance_parameter": False,
    },
    {
        "id": "clearance_legacy",
        "factor": "clearance",
        "label": "Legacy point-mass waypoints (vehicle radius omitted)",
        "clearance": None,
        "requires_clearance_parameter": True,
    },
    {
        "id": "clearance_015",
        "factor": "clearance",
        "label": "Route clearance 0.15 m",
        "clearance": 0.15,
        "requires_clearance_parameter": True,
    },
    {
        "id": "clearance_035",
        "factor": "clearance",
        "label": "Route clearance 0.35 m",
        "clearance": 0.35,
        "requires_clearance_parameter": True,
    },
    {
        "id": "cohorts_singleton",
        "factor": "cohorts",
        "label": "All singleton cohorts (maximally sequential)",
        "clearance": 0.25,
        "cohorts": "singleton",
        "requires_clearance_parameter": False,
    },
    {
        "id": "cohorts_single_team",
        "factor": "cohorts",
        "label": "One cohort containing the whole team (maximally simultaneous)",
        "clearance": 0.25,
        "cohorts": "single_team",
        "requires_clearance_parameter": False,
    },
    {
        "id": "priority_reversed",
        "factor": "priority",
        "label": "Reversed engagement order",
        "clearance": 0.25,
        "priority": "reversed",
        "requires_clearance_parameter": False,
    },
    {
        "id": "priority_uniform",
        "factor": "priority",
        "label": "Uniform zero start delay (staggering removed)",
        "clearance": 0.25,
        "priority": "uniform",
        "requires_clearance_parameter": False,
    },
    {
        "id": "waypoints_coarse",
        "factor": "waypoints",
        "label": "Coarsened route: first waypoint per vehicle only",
        "clearance": 0.25,
        "waypoints": "coarse",
        "requires_clearance_parameter": False,
    },
    {
        "id": "waypoints_direct",
        "factor": "waypoints",
        "label": "Route-free: only goals and the map are supplied",
        "clearance": 0.25,
        "waypoints": "direct",
        "requires_clearance_parameter": False,
    },
)

#: Families whose frozen generator accepts a route-clearance parameter.
CLEARANCE_FAMILIES: frozenset[str] = frozenset(
    {"terminal_admissible_obstacle", "obstacle"}
)


def setting_applies(setting: Mapping[str, Any], family: str) -> tuple[bool, str]:
    """Whether a setting is meaningful for a family, and why not if it is not."""

    if setting.get("requires_clearance_parameter") and family not in CLEARANCE_FAMILIES:
        return False, (
            f"the frozen generator for family {family!r} does not accept a route "
            "clearance parameter, so obstacle inflation cannot be varied for it"
        )
    return True, ""


def _cohort_partition(scenario: Any, mode: str) -> tuple[tuple[int, ...], ...]:
    count = scenario.agent_count
    if mode == "singleton":
        return tuple((agent,) for agent in range(count))
    if mode == "single_team":
        return (tuple(range(count)),)
    raise ValueError(f"unknown cohort mode {mode!r}")


def _start_delays(scenario: Any, mode: str) -> np.ndarray:
    delays = np.asarray(scenario.start_delays, dtype=float).copy()
    if mode == "reversed":
        return delays[::-1].copy()
    if mode == "uniform":
        return np.zeros_like(delays)
    raise ValueError(f"unknown priority mode {mode!r}")


def _waypoints(scenario: Any, mode: str) -> tuple[tuple[np.ndarray, ...], ...]:
    if mode == "coarse":
        return tuple(
            (route[0],) if route else () for route in scenario.waypoints
        )
    if mode == "direct":
        return tuple(() for _ in scenario.waypoints)
    raise ValueError(f"unknown waypoint mode {mode!r}")


def apply_setting(scenario: Any, setting: Mapping[str, Any], scenario_class: Callable):
    """Return a new scenario with one factor changed from the baseline contract.

    ``scenario`` is the frozen generator's output, already built with the
    setting's route clearance where that factor applies. Only the remaining
    factors are applied here.
    """

    cohorts = scenario.coordinated_cohorts
    delays = scenario.start_delays
    waypoints = scenario.waypoints

    if "cohorts" in setting:
        cohorts = _cohort_partition(scenario, setting["cohorts"])
    if "priority" in setting:
        delays = _start_delays(scenario, setting["priority"])
    if "waypoints" in setting:
        waypoints = _waypoints(scenario, setting["waypoints"])

    if cohorts == scenario.coordinated_cohorts and delays is scenario.start_delays \
            and waypoints == scenario.waypoints:
        return scenario

    return scenario_class(
        name=f"{scenario.name}__{setting['id']}",
        initial_positions=scenario.initial_positions,
        initial_velocities=scenario.initial_velocities,
        goal_positions=scenario.goal_positions,
        waypoints=waypoints,
        obstacles=scenario.obstacles,
        start_delays=delays,
        coordinated_cohorts=cohorts,
        vehicle_radius=scenario.vehicle_radius,
        separation_margin=scenario.separation_margin,
        waypoint_tolerance=scenario.waypoint_tolerance,
    )


def route_information_summary(scenario: Any) -> dict[str, Any]:
    """How much coordination information this contract actually carries."""

    waypoint_count = sum(len(route) for route in scenario.waypoints)
    cohorts = scenario.coordinated_cohorts
    delays = np.asarray(scenario.start_delays, dtype=float)
    return {
        "agents": int(scenario.agent_count),
        "total_waypoints": int(waypoint_count),
        "waypoints_per_agent": (
            float(waypoint_count / scenario.agent_count)
            if scenario.agent_count
            else 0.0
        ),
        "declared_cohorts": len(cohorts) if cohorts else None,
        "distinct_start_delays": int(np.unique(delays).size),
        "maximum_start_delay_s": float(delays.max()) if delays.size else 0.0,
        "route_free": waypoint_count == 0,
    }


__all__ = [
    "CLEARANCE_FAMILIES",
    "SETTINGS",
    "apply_setting",
    "route_information_summary",
    "setting_applies",
]
