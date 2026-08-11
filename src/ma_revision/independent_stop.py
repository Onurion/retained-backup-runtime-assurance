"""Fairness audit of the independent-stopping baseline (condition ``D0``).

The frozen campaign recorded 13 of 211 ``D0`` rows raising
``candidate command violates the current slew box``, and the public replication
reproduced the same failure in 4 of 40. Analysis.pdf asks whether that is a
conceptual limitation of independent stopping or an implementation defect, and
whether a fair slew-compatible variant can be built.

Diagnosis
---------
Established by direct probing of the frozen simulator, without modifying it:

1. **The reactive filter respects the rate box.** ``_dynamic_bounds`` returns
   ``previous ± rate·T`` intersected with the magnitude box, and the emergency
   path projects through ``project_action`` against the same previous command.
2. **Every executed command respects the rate box.** Over the surviving prefix of
   a failing case, zero applied-command steps exceed the box and the largest
   observed step is exactly 1.0000 of the allowance: the baseline saturates the
   rate box but never violates it.
3. **The failure is not compute starvation.** It reproduces identically with an
   effectively unbounded planning budget, with the same clearance value.
4. **The failing command comes from the successor-feasibility path.** Neither the
   terminal-hover path nor the emergency fallback is active at the failure;
   ``certified_backup_used`` fires on a small fraction of samples, and the
   observed overshoot is about 2.6 times the single-step allowance, consistent
   with an action that is rate-feasible with respect to the *predicted next*
   command rather than the command being applied now.

The failure is therefore best characterised as a **baseline-construction defect
in how the reactive filter is composed with the one-command admission plan**, not
as evidence that slew-feasible independent stopping is impossible. It occurs
before the command is executed, so it never produces an unsafe or actuation-
infeasible trajectory: the run aborts instead.

What can and cannot be repaired here
------------------------------------
Repairing the composition means changing the command handed to the admission
plan, which lives inside ``simulate_multi_uav``. That file is frozen, because the
protected campaign binds its implementation identity to the SHA-256 of
``src/ma_isrl/*.py``. The precise unblocking change is recorded in
``docs/VALIDATION_BOUNDARY.md`` and flagged ``requires-author-review``.

What *is* reachable through the public interface is the fairness question that
matters most for the manuscript's comparison: whether the baseline is being
disadvantaged by a per-sample computation budget. ``D0_UNBOUNDED`` gives the
baseline an effectively unbounded budget so its admission plan is never
truncated, and every run is repeated so that residual run-to-run variation is
measured rather than assumed away.
"""

from __future__ import annotations

from typing import Any, Mapping

#: Deployed control-period budget, in milliseconds.
DEPLOYED_DEADLINE_MS = 20.0

#: Effectively unbounded per-sample planning budget.
UNBOUNDED_BUDGET_MS = 1.0e6

#: The slew-box construction failure, verbatim from the frozen simulator.
SLEW_FAILURE_MESSAGE = "candidate command violates the current slew box"

#: Failure categories reported separately, as Analysis.pdf section 6 requires.
FAILURE_CATEGORIES: tuple[str, ...] = (
    "baseline_construction_failure",
    "conceptual_task_failure",
    "safety_failure",
    "actuation_infeasibility",
    "deadlock",
    "other_exception",
    "completed",
)


def arm_definitions(controller: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Independent stopping at the deployed budget, at an unbounded budget, and P."""

    margin = float(controller.get("hocbf_robust_margin", 0.01))
    independent = {
        "successor_feasibility_enabled": True,
        "terminal_hover_backup_enabled": True,
        "finite_horizon_backup_enabled": True,
    }
    proposed = {
        "successor_feasibility_enabled": True,
        "terminal_hover_backup_enabled": True,
        "coordinated_backup_enabled": True,
        "coordinated_prefix_steps": int(controller["mission_prefix_steps"]),
        "coordinated_terminal_guidance_slack": float(
            controller["terminal_guidance_slack_m"]
        ),
        "coordinated_incremental_planner_enabled": True,
        "coordinated_measurement_tube_reset_enabled": True,
        "coordinated_handoff_lead_steps": int(controller["handoff_lead_steps"]),
        "coordinated_planner_expansion_quota": int(
            controller["expansion_quota_per_sample"]
        ),
    }
    return {
        "D0": {
            "label": "Independent stopping, deployed 20 ms budget (as in the campaigns)",
            "family": "baseline",
            "simulate": independent,
            "learning": {
                "hocbf_robust_margin": margin,
                "qp_deadline_ms": DEPLOYED_DEADLINE_MS,
            },
        },
        "D0_UNBOUNDED": {
            "label": "Independent stopping, unbounded planning budget (fair variant)",
            "family": "baseline",
            "simulate": independent,
            "learning": {
                "hocbf_robust_margin": margin,
                "qp_deadline_ms": UNBOUNDED_BUDGET_MS,
            },
        },
        "P": {
            "label": "Proposed retained-backup architecture (determinism control)",
            "family": "proposed",
            "simulate": proposed,
            "learning": {
                "hocbf_robust_margin": margin,
                "qp_deadline_ms": DEPLOYED_DEADLINE_MS,
            },
        },
    }


def classify_failure(row: Mapping[str, Any]) -> str:
    """Assign one row to exactly one reportable failure category.

    The distinction the manuscript needs is between a baseline that *fails the
    task* and a baseline that *cannot be constructed*. They are not the same
    evidence and must not be pooled.
    """

    exception = row.get("exception")
    if exception:
        if SLEW_FAILURE_MESSAGE in exception:
            return "baseline_construction_failure"
        return "other_exception"
    extended = row.get("extended") or {}
    categories = extended.get("failure_categories") or {}
    if categories.get("safety_violation") or categories.get("uncertified_fallback"):
        return "safety_failure"
    if categories.get("actuation_magnitude_infeasible") or categories.get(
        "actuation_slew_infeasible"
    ):
        return "actuation_infeasibility"
    if categories.get("deadlock"):
        return "deadlock"
    if categories.get("goal_incomplete") or categories.get("waypoint_incomplete"):
        return "conceptual_task_failure"
    return "completed"


def run_signature(row: Mapping[str, Any]) -> str:
    """A compact, timing-free signature used to detect run-to-run variation."""

    if row.get("exception"):
        return f"exception::{row['exception']}"
    metrics = row.get("metrics") or {}

    def value(key: str, digits: int) -> str:
        raw = metrics.get(key)
        return "nan" if raw is None else f"{raw:.{digits}f}"

    return "ok::" + "|".join(
        (
            value("all_goals_reached_5cm", 0),
            value("all_waypoints_completed", 0),
            value("deadlock_detected", 0),
            value("minimum_pairwise_distance", 9),
            value("integral_physical_cost", 6),
        )
    )


DIAGNOSIS: dict[str, str] = {
    "filter_respects_rate_box": (
        "_dynamic_bounds returns previous +/- rate*T intersected with the "
        "magnitude box, and the emergency path projects through project_action "
        "against the same previous command."
    ),
    "executed_commands_respect_rate_box": (
        "Over the surviving prefix of a failing case, zero applied-command steps "
        "exceed the rate box and the largest observed step is exactly 1.0000 of "
        "the allowance."
    ),
    "not_compute_starvation": (
        "The failure reproduces identically with an effectively unbounded "
        "planning budget, with the same clearance value."
    ),
    "originating_path": (
        "Neither the terminal-hover path nor the emergency fallback is active at "
        "the failure. The observed overshoot is about 2.6 times the single-step "
        "allowance, consistent with an action that is rate-feasible with respect "
        "to the predicted next command rather than the command being applied now."
    ),
    "characterisation": (
        "A baseline-construction defect in how the reactive filter is composed "
        "with the one-command admission plan, not evidence that slew-feasible "
        "independent stopping is impossible. It occurs before execution, so it "
        "never produces an unsafe or actuation-infeasible trajectory."
    ),
    "repair_blocked_because": (
        "The composition lives inside simulate_multi_uav, and src/ma_isrl is "
        "frozen because the protected campaign binds its implementation identity "
        "to the SHA-256 of that directory."
    ),
}


__all__ = [
    "DEPLOYED_DEADLINE_MS",
    "DIAGNOSIS",
    "FAILURE_CATEGORIES",
    "SLEW_FAILURE_MESSAGE",
    "UNBOUNDED_BUDGET_MS",
    "arm_definitions",
    "classify_failure",
    "run_signature",
]
