"""Reproducibility guarantees and their documented limits.

What is deterministic: trajectories, commands, tube radii, planner decisions,
candidate outcomes and every derived non-timing metric, for a fixed seed pair on
a fixed library stack.

What is not: wall-clock timing, and — in the deadline-limited synchronous
protocol only — decisions that depend on wall-clock timing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ma_isrl import (
    LearningParams,
    MultiUAVNoise,
    RobustSampledDataBounds,
    analyze_multi_uav,
    simulate_multi_uav,
    two_uav_crossing_scenario,
)
from ma_revision.planning_modes import arm_definitions
from ma_revision.statistics import (
    case_proportion,
    clopper_pearson,
    holm_adjust,
    paired_continuous_effect,
    paired_risk_difference,
)

ROOT = Path(__file__).resolve().parents[1]

CONTROLLER = {
    "mission_prefix_steps": 25,
    "handoff_lead_steps": 25,
    "expansion_quota_per_sample": 16,
    "terminal_guidance_slack_m": 0.02,
    "braking_gain": 3.0,
    "hocbf_robust_margin": 0.01,
}


def _run(arm: dict, duration: float = 3.0):
    bounds = RobustSampledDataBounds(
        position_error_inf=0.005,
        velocity_error_inf=0.01,
        process_acceleration_inf=0.03,
        sample_period=0.02,
    )
    return simulate_multi_uav(
        two_uav_crossing_scenario(),
        duration=duration,
        noise=MultiUAVNoise(0.005, 0.01, 0.03),
        noise_seed=79050,
        robust_sampled_data_bounds=bounds,
        learning=LearningParams(**arm["learning"]),
        **arm["simulate"],
    )


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------


def test_incremental_execution_is_bitwise_reproducible() -> None:
    arm = arm_definitions(CONTROLLER)["I"]
    first, second = _run(arm), _run(arm)
    np.testing.assert_array_equal(first.states, second.states)
    np.testing.assert_array_equal(first.actions_applied, second.actions_applied)
    np.testing.assert_array_equal(first.measured_states, second.measured_states)
    np.testing.assert_array_equal(
        first.coordinated_incremental_expansions,
        second.coordinated_incremental_expansions,
    )
    np.testing.assert_array_equal(
        first.backup_plan_available, second.backup_plan_available
    )


def test_derived_non_timing_metrics_are_reproducible() -> None:
    arm = arm_definitions(CONTROLLER)["I"]
    first = analyze_multi_uav(_run(arm))
    second = analyze_multi_uav(_run(arm))
    timing_keys = {key for key in first if "ms" in key}
    assert timing_keys, "expected timing keys to be excluded explicitly"
    for key in first:
        if key in timing_keys:
            continue
        if np.isnan(first[key]) and np.isnan(second[key]):
            continue  # e.g. minimum_obstacle_h in an obstacle-free scenario
        assert first[key] == pytest.approx(second[key], rel=0.0, abs=0.0), key


def test_blocking_synchronous_execution_is_reproducible() -> None:
    """The blocking protocol removes the wall-clock dependence of planning."""

    arm = arm_definitions(CONTROLLER)["S_BLOCKING"]
    first, second = _run(arm), _run(arm)
    np.testing.assert_array_equal(first.states, second.states)
    np.testing.assert_array_equal(first.actions_applied, second.actions_applied)


def test_deadline_limited_synchronous_nondeterminism_is_documented() -> None:
    """``S_DEADLINE`` abandons planning on wall-clock time, so it may vary.

    This is expected, not a defect: the deployable synchronous protocol is
    genuinely timing-dependent. The documentation must say so.
    """

    text = (ROOT / "REPRODUCIBILITY.md").read_text(encoding="utf-8")
    assert "S_DEADLINE" in text
    assert "planning deadline exceeded" in text


# --------------------------------------------------------------------------
# Environment declaration
# --------------------------------------------------------------------------


def test_lockfile_pins_every_runtime_dependency() -> None:
    lock = (ROOT / "requirements-lock.txt").read_text(encoding="utf-8")
    pinned = {
        line.split("==")[0].strip()
        for line in lock.splitlines()
        if "==" in line and not line.strip().startswith("#")
    }
    assert {"numpy", "scipy", "matplotlib", "pytest"} <= pinned
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for name in ("numpy", "scipy", "matplotlib"):
        assert name in project


def test_smoke_runner_and_docs_exist() -> None:
    assert (ROOT / "run_smoke_test.py").is_file()
    assert (ROOT / "REPRODUCIBILITY.md").is_file()
    assert (ROOT / "EXPERIMENT_PROTOCOL.md").is_file()
    assert (ROOT / "RESULTS_PROVENANCE.md").is_file()


# --------------------------------------------------------------------------
# Deterministic statistics
# --------------------------------------------------------------------------


def test_bootstrap_effects_are_deterministic() -> None:
    treatment = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    control = [1.5, 2.5, 2.5, 4.5, 5.5, 5.5, 7.5, 8.5]
    first = paired_continuous_effect(treatment, control)
    second = paired_continuous_effect(treatment, control)
    assert first == second
    binary_first = paired_risk_difference(
        [True, True, False, True], [True, False, False, False]
    )
    binary_second = paired_risk_difference(
        [True, True, False, True], [True, False, False, False]
    )
    assert binary_first == binary_second


def test_zero_event_interval_is_case_level_with_exposure_labelled() -> None:
    result = case_proportion([True] * 47, exposure_control_samples=141_000).as_dict()
    assert result["cases"] == 47
    assert result["successes"] == 47
    assert result["ci_upper"] == 1.0
    assert result["ci_lower"] == pytest.approx(0.9247, abs=1e-3)
    assert result["experimental_unit"] == "case"
    assert result["exposure_control_samples"] == 141_000
    assert "not treated as independent Bernoulli trials" in result["exposure_note"]


def test_clopper_pearson_endpoints() -> None:
    assert clopper_pearson(0, 10)[0] == 0.0
    assert clopper_pearson(10, 10)[1] == 1.0
    lower, upper = clopper_pearson(5, 10)
    assert 0.0 < lower < 0.5 < upper < 1.0


def test_holm_adjustment_is_monotone_and_bounded() -> None:
    adjusted = holm_adjust([("a", 0.001), ("b", 0.02), ("c", 0.6)])
    assert adjusted["a"] <= adjusted["b"] <= adjusted["c"]
    assert all(0.0 <= value <= 1.0 for value in adjusted.values())


def test_effect_reporting_carries_the_interpretation_caveat() -> None:
    result = paired_continuous_effect([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0])
    assert "does not establish practical or general algorithmic superiority" in (
        result["interpretation_note"]
    )
    assert "median_paired_difference" in result
    assert "ci_lower" in result and "ci_upper" in result
