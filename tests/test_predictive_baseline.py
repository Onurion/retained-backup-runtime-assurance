"""The predictive baseline must be strong, matched, and honestly described.

The failure mode these tests guard against is a straw man: a "predictive
baseline" that quietly drops the safety or actuation constraints the proposed
method carries, and then loses.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ma_revision.predictive_baseline import (
    DEPLOYED_DEADLINE_MS,
    DIFFERENTIATING_KEYS,
    MATCHED_KEYS,
    MISMATCHES,
    RECEDING_HORIZON_PREFIX_STEPS,
    UNBOUNDED_BUDGET_MS,
    arm_definitions,
    assert_arms_are_matched,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = (
    ROOT / "configs/ma_isrl/wp2_coordinated_backup/predictive_baseline_v1.json"
)


def _runner():
    spec = importlib.util.spec_from_file_location(
        "_run_predictive_baseline", ROOT / "run_predictive_baseline.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def arms(config: dict) -> dict:
    return arm_definitions(config["controller"])


# --------------------------------------------------------------------------
# The baseline is not a straw man
# --------------------------------------------------------------------------


def test_baseline_keeps_every_safety_and_actuation_constraint(arms: dict) -> None:
    """The predictive arm must certify exactly what the proposed arm certifies."""

    proposed = arms["P_NORESET"]["simulate"]
    predictive = arms["RH_RMPC"]["simulate"]
    for key in MATCHED_KEYS:
        assert proposed[key] == predictive[key], key
    # the certification stack itself
    assert predictive["successor_feasibility_enabled"] is True
    assert predictive["terminal_hover_backup_enabled"] is True
    assert predictive["coordinated_backup_enabled"] is True
    assert predictive["safety_filter_kind"] == "centralized"


def test_baseline_is_not_starved_of_computation(arms: dict) -> None:
    """An unbounded-budget variant exists, so 'too little compute' is answerable."""

    assert arms["RH_RMPC"]["learning"]["qp_deadline_ms"] == DEPLOYED_DEADLINE_MS
    assert arms["RH_RMPC_UNBOUNDED"]["learning"]["qp_deadline_ms"] == UNBOUNDED_BUDGET_MS
    assert UNBOUNDED_BUDGET_MS > 1000.0 * DEPLOYED_DEADLINE_MS


def test_only_the_commitment_and_planning_schedule_differ(arms: dict) -> None:
    proposed = arms["P_NORESET"]["simulate"]
    predictive = arms["RH_RMPC"]["simulate"]
    differing = {
        key
        for key in set(proposed) | set(predictive)
        if proposed.get(key) != predictive.get(key)
    }
    assert differing <= set(DIFFERENTIATING_KEYS)
    assert "coordinated_prefix_steps" in differing
    assert "coordinated_incremental_planner_enabled" in differing


def test_the_suffix_reset_difference_is_controlled_not_ignored(arms: dict) -> None:
    """P and P_NORESET bracket the one mechanism the baseline cannot have."""

    assert arms["P"]["simulate"]["coordinated_measurement_tube_reset_enabled"] is True
    assert (
        arms["P_NORESET"]["simulate"]["coordinated_measurement_tube_reset_enabled"]
        is False
    )
    assert (
        arms["RH_RMPC"]["simulate"]["coordinated_measurement_tube_reset_enabled"]
        is False
    )


def test_matching_check_rejects_a_weakened_baseline(arms: dict) -> None:
    broken = {name: {**arm, "simulate": dict(arm["simulate"])} for name, arm in arms.items()}
    broken["RH_RMPC"]["simulate"]["terminal_hover_backup_enabled"] = False
    with pytest.raises(AssertionError, match="terminal_hover_backup_enabled"):
        assert_arms_are_matched(broken)


def test_matching_check_rejects_a_predictive_arm_that_does_not_replan(arms: dict) -> None:
    broken = {name: {**arm, "simulate": dict(arm["simulate"])} for name, arm in arms.items()}
    broken["RH_RMPC"]["simulate"]["coordinated_prefix_steps"] = 25
    with pytest.raises(AssertionError, match="must commit for the minimum horizon"):
        assert_arms_are_matched(broken)


# --------------------------------------------------------------------------
# Receding-horizon behaviour is real, not nominal
# --------------------------------------------------------------------------


def test_the_commitment_horizon_is_the_replanning_period() -> None:
    """The shorter commitment must actually make the controller re-solve more."""

    from ma_isrl import (
        LearningParams,
        MultiUAVNoise,
        RobustSampledDataBounds,
        simulate_multi_uav,
        two_uav_crossing_scenario,
    )

    bounds = RobustSampledDataBounds(
        position_error_inf=0.005,
        velocity_error_inf=0.01,
        process_acceleration_inf=0.03,
        sample_period=0.02,
    )
    shared = dict(
        successor_feasibility_enabled=True,
        terminal_hover_backup_enabled=True,
        coordinated_backup_enabled=True,
        coordinated_incremental_planner_enabled=False,
        coordinated_terminal_guidance_slack=0.02,
    )
    fractions = {}
    for prefix in (RECEDING_HORIZON_PREFIX_STEPS, 25):
        result = simulate_multi_uav(
            two_uav_crossing_scenario(),
            duration=4.0,
            noise=MultiUAVNoise(0.005, 0.01, 0.03),
            noise_seed=77500,
            robust_sampled_data_bounds=bounds,
            learning=LearningParams(hocbf_robust_margin=0.01, qp_deadline_ms=1.0e6),
            coordinated_prefix_steps=prefix,
            **shared,
        )
        built = np.asarray(result.backup_plan_build_ms, dtype=float) > 0.0
        fractions[prefix] = float(built.mean())
    assert fractions[RECEDING_HORIZON_PREFIX_STEPS] > 4.0 * fractions[25], fractions


def test_baseline_enforces_the_slew_limit_it_claims_to() -> None:
    """A receding-horizon run must respect the command-rate box, not clip it."""

    from ma_isrl import (
        LearningParams,
        MultiUAVNoise,
        RobustSampledDataBounds,
        analyze_multi_uav,
        simulate_multi_uav,
        two_uav_crossing_scenario,
    )

    bounds = RobustSampledDataBounds(
        position_error_inf=0.005,
        velocity_error_inf=0.01,
        process_acceleration_inf=0.03,
        sample_period=0.02,
    )
    result = simulate_multi_uav(
        two_uav_crossing_scenario(),
        duration=6.0,
        noise=MultiUAVNoise(0.005, 0.01, 0.03),
        noise_seed=77500,
        robust_sampled_data_bounds=bounds,
        learning=LearningParams(hocbf_robust_margin=0.01, qp_deadline_ms=1.0e6),
        coordinated_prefix_steps=RECEDING_HORIZON_PREFIX_STEPS,
        successor_feasibility_enabled=True,
        terminal_hover_backup_enabled=True,
        coordinated_backup_enabled=True,
        coordinated_incremental_planner_enabled=False,
        coordinated_terminal_guidance_slack=0.02,
    )
    metrics = analyze_multi_uav(result)
    assert metrics["maximum_action_slew_ratio"] <= 1.0 + 1e-9
    assert metrics["maximum_action_limit_ratio"] <= 1.0 + 1e-9
    assert metrics["safety_fallback_fraction"] == 0.0


# --------------------------------------------------------------------------
# Counterfactual accounting
# --------------------------------------------------------------------------


def test_counterfactual_excludes_samples_where_no_solve_was_attempted() -> None:
    """``backup_plan_shifted`` is not a failure signal and must not be used."""

    from ma_revision.predictive_baseline import counterfactual_uncertified_samples

    class FakeResult:
        # two samples attempted a solve; one installed. Two further samples did
        # no solve at all, which must not be counted as uncertified.
        backup_plan_build_ms = np.array([1.0, 2.0, 0.0, 0.0])
        mission_action_admitted = np.array([True, False, True, True])
        mission_action_plan_certified = np.array([True, False, False, False])
        mission_action_planning_timeout = np.array([False, True, False, False])

    counts = counterfactual_uncertified_samples(FakeResult())
    assert counts["solve_attempts"] == 2
    assert counts["solves_installed"] == 1
    assert counts["counterfactual_uncertified_samples"] == 1
    assert counts["solves_timed_out"] == 1
    assert counts["counterfactual_uncertified_fraction"] == pytest.approx(0.25)


# --------------------------------------------------------------------------
# Disclosure and holdout integrity
# --------------------------------------------------------------------------


def test_every_mismatch_is_documented_in_the_configuration(config: dict) -> None:
    assert len(MISMATCHES) >= 5
    selection = config["baseline_selection"]
    assert "not_a_nominal_mpc" in selection
    assert "robust tube MPC" in selection["selected"]
    assert config["receding_horizon"]["replan_period_samples"] == (
        RECEDING_HORIZON_PREFIX_STEPS
    )
    assert config["reporting"]["duration_multiplier"] == 2.0
    assert "truncated" in config["reporting"]["duration_rationale"]


def test_durations_are_doubled_so_a_slower_baseline_is_not_truncated(config: dict) -> None:
    protected = {2: 35.0, 4: 50.0, 6: 75.0}
    for block in config["randomized_blocks"]:
        agents = int(block["agents"])
        assert block["duration_seconds"] == pytest.approx(2.0 * protected[agents])


def test_seeds_stay_in_the_ablations_domain_and_avoid_the_holdout(config: dict) -> None:
    from ma_revision.provenance import SEED_DOMAINS

    ablations = SEED_DOMAINS["ablations"]
    holdout = SEED_DOMAINS["holdout"]
    protected = SEED_DOMAINS["protected"]
    for block in config["randomized_blocks"]:
        for seed in range(
            int(block["scenario_seed_start"]), int(block["scenario_seed_end"]) + 1
        ):
            noise = seed + int(block["noise_seed_offset"])
            assert ablations.contains_scenario(seed)
            assert ablations.contains_noise(noise)
            assert not holdout.contains_scenario(seed)
            assert not protected.contains_scenario(seed)


def test_runner_expansion_matches_the_frozen_counts(config: dict) -> None:
    module = _runner()
    validation = module.validate(config)
    assert len(validation["cases"]) == config["expected_counts"]["cases"]
    assert validation["expected_rows"] == config["expected_counts"]["rows"]
    assert len(validation["documented_mismatches"]) == len(MISMATCHES)
