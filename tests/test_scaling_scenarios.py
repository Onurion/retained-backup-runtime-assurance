"""The revision radial generator must reproduce the frozen one exactly.

The frozen generator refuses any team size other than six or eight, so the
scaling study needs a generator that extends to ten, twelve and sixteen
vehicles. Extending it is only defensible if it is provably the same
construction where both exist.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ma_isrl import randomized_radial_uav_case
from ma_revision.scaling_scenarios import radial_case


def _params_equal(first, second) -> bool:
    if len(first) != len(second):
        return False
    for left, right in zip(first, second):
        left_fields = dataclasses.asdict(left)
        right_fields = dataclasses.asdict(right)
        if set(left_fields) != set(right_fields):
            return False
        for key in left_fields:
            if not np.array_equal(
                np.asarray(left_fields[key]), np.asarray(right_fields[key])
            ):
                return False
    return True


@pytest.mark.parametrize("agents", [6, 8])
@pytest.mark.parametrize("with_obstacle", [False, True])
@pytest.mark.parametrize("seed", [76020, 76031])
def test_reproduces_the_frozen_generator_exactly(
    agents: int, with_obstacle: bool, seed: int
) -> None:
    frozen, frozen_params = randomized_radial_uav_case(
        seed, agents, with_obstacle=with_obstacle
    )
    revision, revision_params = radial_case(
        seed, agents, with_obstacle=with_obstacle
    )

    np.testing.assert_array_equal(frozen.initial_positions, revision.initial_positions)
    np.testing.assert_array_equal(frozen.goal_positions, revision.goal_positions)
    np.testing.assert_array_equal(
        frozen.initial_velocities, revision.initial_velocities
    )
    np.testing.assert_array_equal(frozen.start_delays, revision.start_delays)
    assert frozen.coordinated_cohorts == revision.coordinated_cohorts
    assert frozen.vehicle_radius == revision.vehicle_radius
    assert frozen.separation_margin == revision.separation_margin
    assert frozen.name == revision.name
    assert len(frozen.waypoints) == len(revision.waypoints)
    for frozen_route, revision_route in zip(frozen.waypoints, revision.waypoints):
        assert len(frozen_route) == len(revision_route)
        for left, right in zip(frozen_route, revision_route):
            np.testing.assert_array_equal(left, right)
    assert len(frozen.obstacles) == len(revision.obstacles)
    for left, right in zip(frozen.obstacles, revision.obstacles):
        np.testing.assert_array_equal(left.center, right.center)
        assert left.effective_radius == right.effective_radius
    assert _params_equal(frozen_params, revision_params)


@pytest.mark.parametrize("agents", [10, 12, 16])
def test_extends_beyond_the_frozen_generator(agents: int) -> None:
    with pytest.raises(ValueError, match="6 or 8"):
        randomized_radial_uav_case(76030, agents, with_obstacle=False)
    scenario, params = radial_case(76030, agents, with_obstacle=False)
    assert scenario.agent_count == agents
    assert len(params) == agents
    # the scenario constructor itself refuses an inadmissible start geometry
    assert scenario.minimum_separation_h(scenario.initial_positions) >= 0.0
    assert scenario.coordinated_cohorts == (tuple(range(agents)),)


@pytest.mark.parametrize("agents", [6, 8, 10, 12, 16])
def test_routed_radius_keeps_the_ring_separated(agents: int) -> None:
    """The documented radius formula must actually separate the route ring."""

    scenario, _ = radial_case(76040, agents, with_obstacle=False)
    ring = np.array([route[0] for route in scenario.waypoints])
    distances = [
        float(np.linalg.norm(ring[i] - ring[j]))
        for i in range(agents)
        for j in range(i + 1, agents)
    ]
    # equally spaced points at radius >= sep / sin(pi/N) are at least sep apart
    assert min(distances) >= scenario.minimum_separation - 1e-9


def test_a_team_of_two_is_refused() -> None:
    with pytest.raises(ValueError, match="at least three"):
        radial_case(76050, 2, with_obstacle=False)
