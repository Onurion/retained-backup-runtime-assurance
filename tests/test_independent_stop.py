"""The independent-stopping audit must separate the failure categories.

The manuscript's liveness claim rests on distinguishing a baseline that *failed
the task* from one that *could not be constructed*. Conflating them would
overstate the proposed architecture's advantage.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from ma_revision.independent_stop import (
    DEPLOYED_DEADLINE_MS,
    DIAGNOSIS,
    FAILURE_CATEGORIES,
    SLEW_FAILURE_MESSAGE,
    UNBOUNDED_BUDGET_MS,
    arm_definitions,
    classify_failure,
    run_signature,
)

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "experiments/ablations/independent_stop_fairness_v1"

CONTROLLER = {
    "mission_prefix_steps": 25,
    "handoff_lead_steps": 25,
    "expansion_quota_per_sample": 16,
    "terminal_guidance_slack_m": 0.02,
    "hocbf_robust_margin": 0.01,
}


def _runner():
    spec = importlib.util.spec_from_file_location(
        "_run_independent_stop", ROOT / "run_independent_stop_fairness.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# Failure classification
# --------------------------------------------------------------------------


def _row(exception=None, **flags):
    categories = {
        "safety_violation": False,
        "uncertified_fallback": False,
        "lost_certified_continuation": False,
        "deadlock": False,
        "goal_incomplete": False,
        "waypoint_incomplete": False,
        "actuation_magnitude_infeasible": False,
        "actuation_slew_infeasible": False,
    }
    categories.update(flags)
    return {"exception": exception, "extended": {"failure_categories": categories}}


def test_a_construction_failure_is_not_a_task_failure() -> None:
    row = _row(exception=f"ValueError: {SLEW_FAILURE_MESSAGE} (minimum clearance -0.2)")
    assert classify_failure(row) == "baseline_construction_failure"


def test_other_exceptions_are_not_labelled_construction_failures() -> None:
    assert classify_failure(_row(exception="RuntimeError: something else")) == (
        "other_exception"
    )


def test_task_and_safety_failures_are_distinguished() -> None:
    assert classify_failure(_row(deadlock=True)) == "deadlock"
    assert classify_failure(_row(goal_incomplete=True)) == "conceptual_task_failure"
    assert classify_failure(_row(safety_violation=True)) == "safety_failure"
    assert classify_failure(_row(uncertified_fallback=True)) == "safety_failure"
    assert classify_failure(_row(actuation_slew_infeasible=True)) == (
        "actuation_infeasibility"
    )
    assert classify_failure(_row()) == "completed"


def test_safety_outranks_liveness_in_the_classification() -> None:
    """A run that is both unsafe and deadlocked must be reported as unsafe."""

    assert classify_failure(_row(safety_violation=True, deadlock=True)) == (
        "safety_failure"
    )


def test_every_category_is_declared() -> None:
    produced = {
        classify_failure(_row(exception=f"ValueError: {SLEW_FAILURE_MESSAGE}")),
        classify_failure(_row(exception="RuntimeError: x")),
        classify_failure(_row(safety_violation=True)),
        classify_failure(_row(actuation_slew_infeasible=True)),
        classify_failure(_row(deadlock=True)),
        classify_failure(_row(goal_incomplete=True)),
        classify_failure(_row()),
    }
    assert produced <= set(FAILURE_CATEGORIES)


# --------------------------------------------------------------------------
# Run signatures detect variation
# --------------------------------------------------------------------------


def test_signature_separates_differing_runs() -> None:
    base = {
        "exception": None,
        "metrics": {
            "all_goals_reached_5cm": 1.0,
            "all_waypoints_completed": 1.0,
            "deadlock_detected": 0.0,
            "minimum_pairwise_distance": 1.234567891,
            "integral_physical_cost": 1628.596408,
        },
    }
    same = json.loads(json.dumps(base))
    assert run_signature(base) == run_signature(same)

    differing = json.loads(json.dumps(base))
    differing["metrics"]["integral_physical_cost"] = 1632.476526
    assert run_signature(base) != run_signature(differing)


def test_signature_ignores_wall_clock_quantities() -> None:
    """Timing varies by design and must not be mistaken for non-reproducibility."""

    base = {
        "exception": None,
        "metrics": {
            "all_goals_reached_5cm": 1.0,
            "all_waypoints_completed": 1.0,
            "deadlock_detected": 0.0,
            "minimum_pairwise_distance": 1.0,
            "integral_physical_cost": 2.0,
            "safety_p99_solve_ms": 3.0,
        },
    }
    slower = json.loads(json.dumps(base))
    slower["metrics"]["safety_p99_solve_ms"] = 9.9
    assert run_signature(base) == run_signature(slower)


def test_an_exception_signature_records_the_message() -> None:
    row = {"exception": f"ValueError: {SLEW_FAILURE_MESSAGE} (minimum clearance -0.19)"}
    assert run_signature(row).startswith("exception::")
    assert SLEW_FAILURE_MESSAGE in run_signature(row)


# --------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------


def test_the_fair_variant_differs_only_in_its_planning_budget() -> None:
    arms = arm_definitions(CONTROLLER)
    assert arms["D0"]["simulate"] == arms["D0_UNBOUNDED"]["simulate"]
    assert arms["D0"]["learning"]["qp_deadline_ms"] == DEPLOYED_DEADLINE_MS
    assert arms["D0_UNBOUNDED"]["learning"]["qp_deadline_ms"] == UNBOUNDED_BUDGET_MS


def test_the_control_arm_is_the_deployed_proposed_controller() -> None:
    arms = arm_definitions(CONTROLLER)
    proposed = arms["P"]["simulate"]
    assert proposed["coordinated_incremental_planner_enabled"] is True
    assert proposed["coordinated_measurement_tube_reset_enabled"] is True
    assert arms["P"]["learning"]["qp_deadline_ms"] == DEPLOYED_DEADLINE_MS
    assert arms["P"]["family"] == "proposed"


def test_the_diagnosis_is_recorded_with_the_campaign() -> None:
    for key in (
        "filter_respects_rate_box",
        "executed_commands_respect_rate_box",
        "not_compute_starvation",
        "originating_path",
        "characterisation",
        "repair_blocked_because",
    ):
        assert key in DIAGNOSIS and DIAGNOSIS[key]
    assert "not evidence that slew-feasible independent stopping is impossible" in (
        DIAGNOSIS["characterisation"]
    )


def test_runner_repeats_every_run() -> None:
    module = _runner()
    validation = module.validate()
    assert validation["repeats"] >= 2
    assert validation["expected_rows"] == (
        len(validation["cases"]) * len(validation["arms"]) * validation["repeats"]
    )
    assert "wall-clock" in validation["why_repeats"]


# --------------------------------------------------------------------------
# Executed campaign
# --------------------------------------------------------------------------


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="fairness audit not analysed"
)
def test_recorded_audit_separates_construction_from_task_failure() -> None:
    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    for arm, entry in analysis["arms"].items():
        counts = entry["failure_categories"]
        assert sum(counts.values()) == entry["rows"], arm
        # rows the baseline could not construct are excluded from task outcomes
        assert entry["executed_rows"] + counts["baseline_construction_failure"] + counts[
            "other_exception"
        ] == entry["rows"], arm
        assert entry["safe_plus_goal_among_executed"]["cases"] == entry["executed_rows"]


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="fairness audit not analysed"
)
def test_the_proposed_controller_is_reproducible_in_the_audit() -> None:
    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    proposed = analysis["arms"].get("P")
    if proposed is None:
        pytest.skip("control arm not executed")
    assert proposed["reproducibility"]["cases_varying"] == 0
