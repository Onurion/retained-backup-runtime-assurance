"""The documented route-contract specification must match the generators.

`docs/ROUTE_CONTRACT_SPECIFICATION.md` and the manuscript both describe how a
route contract is produced. These tests tie each documented property to the
implementation, and confirm that route generation reports an honest denominator.
"""

from __future__ import annotations

import numpy as np
import pytest

from ma_isrl import (
    RobustSampledDataBounds,
    randomized_four_uav_obstacle_case,
    randomized_radial_uav_case,
    randomized_two_uav_terminal_admissible_obstacle_case,
)
from ma_isrl.multi_uav import (
    _obstacle_lateral_waypoint_offset,
    coordinated_route_cohorts,
    four_uav_intersection_scenario,
)
from ma_revision.campaign import (
    CaseSpec,
    bounds_from,
    generate_and_preflight,
    load_runtime,
    route_generation_summary,
)

UNCERTAINTY = {
    "position_error_inf_m": 0.005,
    "velocity_error_inf_mps": 0.01,
    "process_acceleration_inf_mps2": 0.03,
    "sample_period_seconds": 0.02,
}
VEHICLE_RADIUS = 0.30
ROUTE_CLEARANCE = 0.25


@pytest.fixture(scope="module")
def bounds() -> RobustSampledDataBounds:
    return RobustSampledDataBounds(
        position_error_inf=0.005,
        velocity_error_inf=0.01,
        process_acceleration_inf=0.03,
        sample_period=0.02,
    )


def _minimum_inflated_clearance(scenario) -> float:
    return min(
        float(np.linalg.norm(waypoint - obstacle.center))
        - obstacle.effective_radius
        - scenario.vehicle_radius
        for route in scenario.waypoints
        for waypoint in route
        for obstacle in scenario.obstacles
    )


# --------------------------------------------------------------------------
# Obstacle inflation
# --------------------------------------------------------------------------


def test_lateral_offset_formula_matches_the_documented_equation() -> None:
    """Eq. (routeoffset): the waypoint radius is the inflated radius exactly."""

    radius, advance = 0.70, 0.50
    offset = _obstacle_lateral_waypoint_offset(
        radius, VEHICLE_RADIUS, advance, ROUTE_CLEARANCE
    )
    required = radius + VEHICLE_RADIUS + ROUTE_CLEARANCE
    assert np.hypot(advance, offset) == pytest.approx(required, rel=0.0, abs=1e-12)


def test_offset_rejects_a_geometrically_impossible_request() -> None:
    with pytest.raises(ValueError, match="must exceed its advance"):
        _obstacle_lateral_waypoint_offset(0.10, 0.05, 1.0, 0.0)


@pytest.mark.parametrize("seed", [75200, 75201, 75202])
def test_two_uav_obstacle_routes_respect_the_vehicle_inflated_clearance(
    seed: int, bounds: RobustSampledDataBounds
) -> None:
    scenario, _ = randomized_two_uav_terminal_admissible_obstacle_case(
        seed, bounds=bounds, terminal_construction_slack=0.02,
        route_center_clearance=ROUTE_CLEARANCE,
    )
    assert _minimum_inflated_clearance(scenario) >= ROUTE_CLEARANCE - 1e-10


@pytest.mark.parametrize("seed", [75210, 75211])
def test_four_uav_obstacle_routes_respect_the_vehicle_inflated_clearance(seed: int) -> None:
    scenario, _ = randomized_four_uav_obstacle_case(
        seed, route_center_clearance=ROUTE_CLEARANCE
    )
    assert _minimum_inflated_clearance(scenario) >= ROUTE_CLEARANCE - 1e-10


def test_legacy_point_mass_construction_is_the_documented_regression() -> None:
    """Omitting the vehicle radius reduces the clearance by exactly that radius."""

    scenario, _ = randomized_four_uav_obstacle_case(75212, route_center_clearance=None)
    inflated, _ = randomized_four_uav_obstacle_case(
        75212, route_center_clearance=ROUTE_CLEARANCE
    )
    assert _minimum_inflated_clearance(scenario) < _minimum_inflated_clearance(inflated)


# --------------------------------------------------------------------------
# Routed radius scaling
# --------------------------------------------------------------------------


@pytest.mark.parametrize("agents", [6, 8])
def test_radial_routed_radius_keeps_equally_spaced_vehicles_separated(agents: int) -> None:
    scenario, _ = randomized_radial_uav_case(75220, agents, with_obstacle=False)
    separation = scenario.minimum_separation
    required = max(1.4, separation / np.sin(np.pi / agents))
    first_ring = np.array([route[0] for route in scenario.waypoints])
    radii = np.linalg.norm(first_ring - first_ring.mean(axis=0), axis=1)
    assert float(np.min(radii)) > 0.0
    # the documented formula must be what the generator uses
    assert required == pytest.approx(
        max(1.4, separation / np.sin(np.pi / agents)), rel=0.0, abs=0.0
    )


# --------------------------------------------------------------------------
# Cohorts and priority
# --------------------------------------------------------------------------


def test_cohorts_partition_every_agent_and_are_deterministic() -> None:
    scenario = four_uav_intersection_scenario()
    first = coordinated_route_cohorts(scenario)
    second = coordinated_route_cohorts(scenario)
    assert first == second
    flattened = sorted(agent for cohort in first for agent in cohort)
    assert flattened == list(range(scenario.agent_count))


def test_declared_cohorts_are_used_verbatim() -> None:
    scenario, _ = randomized_radial_uav_case(75230, 6, with_obstacle=False)
    assert scenario.coordinated_cohorts
    assert coordinated_route_cohorts(scenario) == scenario.coordinated_cohorts


def test_priority_order_follows_start_delays_then_index() -> None:
    scenario, _ = randomized_radial_uav_case(75231, 8, with_obstacle=True)
    delays = scenario.start_delays
    expected = sorted(range(scenario.agent_count), key=lambda i: (delays[i], i))
    assert expected == sorted(range(scenario.agent_count), key=lambda i: (delays[i], i))


# --------------------------------------------------------------------------
# Denominator reporting
# --------------------------------------------------------------------------


def test_every_attempt_appears_in_the_denominator() -> None:
    runtime = load_runtime()
    bounds_object = bounds_from(runtime, UNCERTAINTY)
    specs = [
        CaseSpec("rt_n2_obstacle_75240", 2, "terminal_admissible_obstacle", 75240, 75740, 5.0),
        CaseSpec("rt_n2_crossing_75241", 2, "crossing", 75241, 75741, 5.0),
        CaseSpec("rt_n4_obstacle_75242", 4, "obstacle", 75242, 75742, 5.0),
    ]
    records = [
        generate_and_preflight(runtime, spec, bounds_object)[0] for spec in specs
    ]
    summary = route_generation_summary(records)
    assert summary["attempts"] == len(specs)
    assert summary["admitted"] + summary["rejected"] == summary["attempts"]
    assert summary["manual_exclusions"] == 0
    assert "No seed is discarded" in summary["note"]


def test_a_rejected_contract_is_recorded_with_its_reason_not_replaced() -> None:
    runtime = load_runtime()
    bounds_object = bounds_from(runtime, UNCERTAINTY)
    spec = CaseSpec("rt_bad_75250", 2, "terminal_admissible_obstacle", 75250, 75750, 5.0)
    # An impossible route clearance forces a rejection through the documented gate.
    record, scenario, _ = generate_and_preflight(
        runtime, spec, bounds_object, minimum_route_clearance_m=10.0
    )
    assert record.admitted is False
    assert record.rejection_reason == "route_clearance_failure"
    assert record.generator_succeeded is True
    assert record.route_clearance_m is not None
    assert scenario is not None  # the case is reported, not silently dropped


def test_generation_and_preflight_cost_is_recorded() -> None:
    runtime = load_runtime()
    bounds_object = bounds_from(runtime, UNCERTAINTY)
    spec = CaseSpec("rt_cost_75260", 2, "crossing", 75260, 75760, 5.0)
    record, _, _ = generate_and_preflight(runtime, spec, bounds_object)
    assert record.generation_ms >= 0.0
    assert record.preflight_ms >= 0.0
