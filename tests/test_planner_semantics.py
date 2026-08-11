"""The documented expansion/certification work model must match the code.

These tests tie every count in ``ma_revision.planner_semantics`` to the array
shapes the frozen planner actually forms, so the manuscript can state the work
model without asserting an unverified complexity class.
"""

from __future__ import annotations

import numpy as np
import pytest

from ma_isrl import (
    RobustSampledDataBounds,
    default_multi_uav_params,
    two_uav_crossing_scenario,
)
from ma_isrl.wp2_backup_plan import (
    IncrementalCoordinatedHandoffBuilder,
    build_coordinated_backup_plan,
    build_finite_horizon_backup_plan,
)
from ma_revision.planner_semantics import (
    CANDIDATE_ATTEMPT_OUTCOMES,
    CANDIDATE_REJECTION_REASONS,
    CertificationWork,
    ExpansionWork,
    retained_state_entries,
    work_report,
)


@pytest.fixture(scope="module")
def bounds() -> RobustSampledDataBounds:
    return RobustSampledDataBounds(
        position_error_inf=0.005,
        velocity_error_inf=0.01,
        process_acceleration_inf=0.03,
        sample_period=0.02,
    )


@pytest.fixture(scope="module")
def stopping_plan(bounds: RobustSampledDataBounds):
    scenario = two_uav_crossing_scenario()
    params = default_multi_uav_params(scenario.agent_count)
    plan = build_finite_horizon_backup_plan(
        np.hstack([scenario.initial_positions, scenario.initial_velocities]),
        np.zeros((scenario.agent_count, 3)),
        scenario,
        params,
        bounds,
        maximum_steps=300,
    )
    assert plan.valid, plan.reason
    return scenario, params, plan


# --------------------------------------------------------------------------
# One expansion is one loop iteration of the generator
# --------------------------------------------------------------------------


def test_one_advance_consumes_at_most_the_quota_expansions(
    stopping_plan, bounds: RobustSampledDataBounds
) -> None:
    scenario, params, plan = stopping_plan
    builder = IncrementalCoordinatedHandoffBuilder(
        plan,
        handoff_step=min(25, plan.horizon_steps - 1),
        targets=scenario.goal_positions,
        active_agents=np.ones(scenario.agent_count, dtype=bool),
        target_generation=0,
        scenario=scenario,
        params=params,
        bounds=bounds,
        expansion_quota=4,
    )
    for _ in range(200):
        builder.advance()
        assert builder.last_advance_expansions <= 4
        if builder.complete:
            break
    assert builder.complete
    # Every advance except the terminating one consumes the full quota, so the
    # total is bounded by quota * calls and grows one call at a time.
    assert builder.total_expansions <= 4 * builder.advance_calls


def test_expansion_count_is_the_plan_horizon(
    stopping_plan, bounds: RobustSampledDataBounds
) -> None:
    """The construction performs one expansion per generated plan step."""

    scenario, params, plan = stopping_plan
    builder = IncrementalCoordinatedHandoffBuilder(
        plan,
        handoff_step=min(25, plan.horizon_steps - 1),
        targets=scenario.goal_positions,
        active_agents=np.ones(scenario.agent_count, dtype=bool),
        target_generation=0,
        scenario=scenario,
        params=params,
        bounds=bounds,
        expansion_quota=1,
    )
    while not builder.complete:
        builder.advance()
    replacement = builder.handoff.replacement_plan
    if replacement.valid:
        assert builder.total_expansions == replacement.horizon_steps


def test_retained_state_survives_between_advances_without_recomputation(
    stopping_plan, bounds: RobustSampledDataBounds
) -> None:
    """A suspended construction and a single-shot construction agree exactly."""

    scenario, params, plan = stopping_plan
    handoff_step = min(25, plan.horizon_steps - 1)
    targets = scenario.goal_positions
    active = np.ones(scenario.agent_count, dtype=bool)

    builder = IncrementalCoordinatedHandoffBuilder(
        plan,
        handoff_step=handoff_step,
        targets=targets,
        active_agents=active,
        target_generation=0,
        scenario=scenario,
        params=params,
        bounds=bounds,
        expansion_quota=3,
    )
    while not builder.complete:
        builder.advance()
    incremental = builder.handoff.replacement_plan

    single_shot = build_coordinated_backup_plan(
        plan.center_states[handoff_step],
        plan.nominal_actions[handoff_step - 1],
        plan.nominal_actions[handoff_step],
        targets,
        active,
        scenario,
        params,
        bounds,
        mission_prefix_steps=25,
        maximum_steps=300,
        initial_tube_p_radii=plan.tube_p_radii[handoff_step],
        fixed_first_nominal_actions=plan.nominal_actions[handoff_step],
        certified_first_slew_clearance=max(0.0, plan.minimum_slew_clearance),
    )
    assert incremental.valid == single_shot.valid
    assert incremental.reason == single_shot.reason
    assert incremental.horizon_steps == single_shot.horizon_steps
    np.testing.assert_array_equal(
        incremental.center_states, single_shot.center_states
    )
    np.testing.assert_array_equal(
        incremental.nominal_actions, single_shot.nominal_actions
    )


# --------------------------------------------------------------------------
# Certification check counts match the arrays the planner forms
# --------------------------------------------------------------------------


def test_certification_counts_match_the_planner_array_shapes(stopping_plan) -> None:
    scenario, _, plan = stopping_plan
    agents = scenario.agent_count
    obstacles = len(scenario.obstacles)
    horizon = plan.horizon_steps
    model = CertificationWork(agents, obstacles, horizon)

    assert plan.nominal_actions.shape == (horizon, agents, 3)
    assert plan.tube_p_radii.shape == (horizon + 1, agents, 3)
    assert plan.center_states.shape == (horizon + 1, agents, 6)

    # one whole-interval pairwise clearance per unordered pair per step
    assert model.interval_pairwise_checks == horizon * (agents * (agents - 1) // 2)
    # magnitude and slew are checked per agent per axis per step
    assert model.magnitude_checks == plan.nominal_actions.size
    assert model.slew_checks == plan.nominal_actions.size
    assert model.interval_obstacle_checks == horizon * agents * obstacles


def test_pairwise_work_is_quadratic_in_the_team_size() -> None:
    counts = [ExpansionWork(n, 1).pairwise_repulsion_entries for n in (2, 4, 8, 16)]
    assert counts == [4, 16, 64, 256]
    pairs = [CertificationWork(n, 1, 100).interval_pairwise_checks for n in (2, 4, 8, 16)]
    assert pairs == [100, 600, 2800, 12000]


def test_retained_state_grows_linearly_in_agents_and_horizon() -> None:
    base = retained_state_entries(2, 300)["total_float64_entries"]
    assert retained_state_entries(4, 300)["total_float64_entries"] == 2 * base
    assert retained_state_entries(2, 600)["total_float64_entries"] > 2 * base - 100


def test_work_report_is_self_consistent() -> None:
    report = work_report(8, 1, horizon=120)
    certification = report["certification"]
    assert certification["total_geometry_checks"] == (
        certification["interval_pairwise_checks"]
        + certification["interval_obstacle_checks"]
        + certification["terminal_geometry_checks"]
    )
    assert certification["total_checks"] >= certification["total_geometry_checks"]
    assert report["retained_state_bytes"] > 0


# --------------------------------------------------------------------------
# Failure vocabulary
# --------------------------------------------------------------------------


def test_documented_rejection_reasons_exist_in_the_planner_source() -> None:
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "src/ma_isrl/wp2_backup_plan.py"
    ).read_text(encoding="utf-8")
    for reason in CANDIDATE_REJECTION_REASONS:
        assert reason in source, reason


def test_documented_attempt_outcomes_exist_in_the_execution_loop() -> None:
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "src/ma_isrl/multi_uav.py"
    ).read_text(encoding="utf-8")
    for outcome in CANDIDATE_ATTEMPT_OUTCOMES:
        assert f'"{outcome}"' in source, outcome
