"""The incremental and synchronous arms must be genuinely matched.

These tests encode the fairness requirement itself, and they encode the exact
defect that made the protected ``A_SYNC`` ablation procedurally invalid, so the
same mistake cannot be reintroduced silently.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from ma_revision.planning_modes import (
    DEPLOYED_DEADLINE_MS,
    DIFFERENTIATING_KEYS,
    MATCHED_KEYS,
    UNBOUNDED_BUDGET_MS,
    arm_definitions,
    assert_arms_are_matched,
    matched_arm_ids,
)
from ma_revision.provenance import SEED_DOMAINS

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = (
    ROOT / "configs/ma_isrl/wp2_coordinated_backup/incremental_vs_synchronous_holdout_v1.json"
)


def _runner():
    spec = importlib.util.spec_from_file_location(
        "_run_incremental_vs_synchronous", ROOT / "run_incremental_vs_synchronous.py"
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
# Matching
# --------------------------------------------------------------------------


def test_matched_arms_share_every_applicable_setting(arms: dict) -> None:
    assert_arms_are_matched(arms)


def test_only_the_planning_schedule_differs(arms: dict) -> None:
    incremental = arms["I"]["simulate"]
    synchronous = arms["S_DEADLINE"]["simulate"]
    differing = {
        key
        for key in set(incremental) | set(synchronous)
        if incremental.get(key) != synchronous.get(key)
    }
    assert differing <= set(DIFFERENTIATING_KEYS)
    assert "coordinated_incremental_planner_enabled" in differing
    for key in MATCHED_KEYS:
        assert incremental[key] == synchronous[key]


def test_shared_settings_cover_dynamics_routes_limits_and_certification(arms: dict) -> None:
    shared = arms["I"]["simulate"]
    # identical certification stack and identical retained-plan machinery
    assert shared["successor_feasibility_enabled"] is True
    assert shared["terminal_hover_backup_enabled"] is True
    assert shared["coordinated_backup_enabled"] is True
    assert shared["safety_filter_kind"] == "centralized"
    # identical planning horizon / prefix
    assert shared["coordinated_prefix_steps"] == 25
    assert shared["coordinated_terminal_guidance_slack"] == pytest.approx(0.02)


def test_matched_arms_disable_the_incremental_only_suffix_reset(arms: dict) -> None:
    for name in matched_arm_ids(arms):
        assert arms[name]["simulate"]["coordinated_measurement_tube_reset_enabled"] is False


def test_reference_arm_is_excluded_from_the_matched_comparison(arms: dict) -> None:
    assert arms["P_REFERENCE"]["matched"] is False
    assert "P_REFERENCE" not in matched_arm_ids(arms)
    assert arms["P_REFERENCE"]["simulate"]["coordinated_measurement_tube_reset_enabled"] is True


def test_enabling_the_reset_in_a_matched_arm_is_rejected(arms: dict) -> None:
    broken = {
        name: {
            **arm,
            "simulate": {
                **arm["simulate"],
                "coordinated_measurement_tube_reset_enabled": True,
            },
        }
        for name, arm in arms.items()
    }
    with pytest.raises(AssertionError, match="incremental-only suffix reset"):
        assert_arms_are_matched(broken)


def test_a_mismatched_prefix_length_is_rejected(arms: dict) -> None:
    broken = {name: {**arm, "simulate": dict(arm["simulate"])} for name, arm in arms.items()}
    broken["S_DEADLINE"]["simulate"]["coordinated_prefix_steps"] = 12
    with pytest.raises(AssertionError, match="coordinated_prefix_steps"):
        assert_arms_are_matched(broken)


# --------------------------------------------------------------------------
# The defect that invalidated the protected A_SYNC ablation
# --------------------------------------------------------------------------


def test_the_protected_a_sync_combination_is_rejected_by_the_simulator() -> None:
    """Reproduce the exact root cause without touching the protected campaign."""

    from ma_isrl import (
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
    with pytest.raises(ValueError, match="measurement tube reset requires incremental"):
        simulate_multi_uav(
            two_uav_crossing_scenario(),
            duration=0.1,
            robust_sampled_data_bounds=bounds,
            successor_feasibility_enabled=True,
            terminal_hover_backup_enabled=True,
            coordinated_backup_enabled=True,
            coordinated_incremental_planner_enabled=False,
            coordinated_measurement_tube_reset_enabled=True,
        )


def test_the_replacement_synchronous_arm_is_accepted_by_the_simulator(arms: dict) -> None:
    from ma_isrl import (
        LearningParams,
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
    for name in ("S_DEADLINE", "S_BLOCKING"):
        result = simulate_multi_uav(
            two_uav_crossing_scenario(),
            duration=0.2,
            robust_sampled_data_bounds=bounds,
            learning=LearningParams(**arms[name]["learning"]),
            **arms[name]["simulate"],
        )
        assert result.coordinated_incremental_planner_enabled is False
        assert result.coordinated_backup_enabled is True
        assert bool(result.backup_plan_available.all())


# --------------------------------------------------------------------------
# Blocking protocol semantics
# --------------------------------------------------------------------------


def test_blocking_arm_has_an_effectively_unbounded_planning_budget(arms: dict) -> None:
    assert arms["S_BLOCKING"]["learning"]["qp_deadline_ms"] == UNBOUNDED_BUDGET_MS
    assert arms["S_DEADLINE"]["learning"]["qp_deadline_ms"] == DEPLOYED_DEADLINE_MS
    assert UNBOUNDED_BUDGET_MS > 1000.0 * DEPLOYED_DEADLINE_MS


def test_incremental_trajectory_is_independent_of_the_deadline_bookkeeping(arms: dict) -> None:
    """``I`` and ``I_UNBOUNDED`` must produce identical executions.

    With the suffix reset disabled, ``qp_deadline_ms`` only affects reported
    deadline bookkeeping in the incremental arm. Confirming that keeps the
    comparison against ``S_BLOCKING`` honest: the incremental arm is not
    silently helped or hurt by the larger budget.
    """

    import numpy as np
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
    noise = MultiUAVNoise(0.005, 0.01, 0.03)
    outputs = []
    for name in ("I", "I_UNBOUNDED"):
        outputs.append(
            simulate_multi_uav(
                two_uav_crossing_scenario(),
                duration=2.0,
                noise=noise,
                noise_seed=70500,
                robust_sampled_data_bounds=bounds,
                learning=LearningParams(**arms[name]["learning"]),
                **arms[name]["simulate"],
            )
        )
    assert np.array_equal(outputs[0].states, outputs[1].states)
    assert np.array_equal(outputs[0].actions_applied, outputs[1].actions_applied)
    assert np.array_equal(
        outputs[0].coordinated_incremental_expansions,
        outputs[1].coordinated_incremental_expansions,
    )


# --------------------------------------------------------------------------
# Holdout integrity
# --------------------------------------------------------------------------


def test_holdout_seeds_never_enter_the_protected_domain(config: dict) -> None:
    protected = SEED_DOMAINS["protected"]
    for block in config["randomized_blocks"]:
        for seed in range(
            int(block["scenario_seed_start"]), int(block["scenario_seed_end"]) + 1
        ):
            assert not protected.contains_scenario(seed)
            assert not protected.contains_noise(seed + int(block["noise_seed_offset"]))


def test_configuration_is_frozen_before_execution_and_declares_the_defect(config: dict) -> None:
    assert config["configuration_status"] == "frozen_before_execution"
    predecessor = config["invalidated_predecessor"]
    assert predecessor["rows"] == 12
    assert "measurement tube reset requires incremental" in predecessor["root_cause"]
    assert "not repaired" in predecessor["disposition"]
    assert "No parameter is adjusted after any row has run" in config["tuning_policy"]


def test_runner_expansion_matches_the_frozen_counts(config: dict) -> None:
    module = _runner()
    validation = module.validate(config)
    assert len(validation["cases"]) == config["expected_counts"]["cases"]
    assert validation["expected_rows"] == config["expected_counts"]["rows"]
    assert sorted(validation["matched_arms"]) == sorted(config["matched_arms"])


def test_runner_rejects_a_seed_outside_the_holdout_domain(config: dict) -> None:
    from ma_revision.provenance import SeedDomainError

    module = _runner()
    tampered = json.loads(json.dumps(config))
    tampered["randomized_blocks"][0]["scenario_seed_start"] = 60000
    tampered["randomized_blocks"][0]["scenario_seed_end"] = 60019
    with pytest.raises(SeedDomainError):
        module.expand_cases(tampered)
