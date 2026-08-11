import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "analyze_wp2_manuscript_protected_v3.py"
SPEC = importlib.util.spec_from_file_location("manuscript_protected_v3_analysis", RUNNER)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_frozen_v3_analysis_preserves_primary_and_failure_accounting() -> None:
    data, digest = MODULE._load(MODULE.DEFAULT_SUMMARY)
    result = MODULE.analyze(data, digest)
    proposed = result["proposed_overall"]
    assert proposed["cases"] == 211
    assert proposed["passed"] == 211
    assert proposed["control_samples"] == 682_000
    assert proposed["unsafe_cases"] == 0
    assert proposed["fallback_cases"] == 0
    assert proposed["deadlock_cases"] == 0
    assert proposed["deadline_miss_samples"] == 0
    assert proposed["maximum_expansions_per_sample"] == 16.0

    conditions = {row["condition"]: row for row in result["conditions"]}
    assert conditions["N"]["unsafe_cases"] == 81
    assert conditions["D0"]["deadlock_cases"] == 95
    assert result["mechanism"]["d0_executable_liveness_failures_repaired_by_p"] == 68
    assert len(result["stratified_outcomes"]) == 95
    assert all(
        row["goal_complete_cases"] == row["cases"]
        for row in result["stratified_outcomes"]
        if row["condition"] == "P"
    )


def test_synchronous_ablation_is_invalid_not_a_performance_result() -> None:
    data, digest = MODULE._load(MODULE.DEFAULT_SUMMARY)
    result = MODULE.analyze(data, digest)
    ablations = {row["ablation"]: row for row in result["ablations"]}
    synchronous = ablations["A_SYNC"]
    assert synchronous["rows"] == 12
    assert synchronous["exceptions"] == 12
    assert synchronous["valid_comparison"] is False
    assert "paired_goal_risk_difference" not in synchronous
