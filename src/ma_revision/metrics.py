"""Extended per-case metrics derived from a :class:`MultiUAVResult`.

``ma_isrl.analyze_multi_uav`` already reports safety, liveness and aggregate
timing.  The revision needs several further quantities that the incremental
versus synchronous comparison depends on — per-sample planning work, the
longest uninterrupted planning block, candidate acceptance and rejection
counts, exposure without an executable certified continuation, path length, and
threshold exceedances against an explicitly declared reporting threshold.

Everything here is computed from data the frozen simulator already logs, so no
change to ``src/ma_isrl`` is required.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


#: Declared online-computation reporting threshold, in milliseconds.  This is a
#: reporting threshold on a declared host, not a real-time guarantee.
REPORTING_THRESHOLD_MS = 20.0


def _quantiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {
            "count": 0,
            "mean_ms": float("nan"),
            "median_ms": float("nan"),
            "p95_ms": float("nan"),
            "p99_ms": float("nan"),
            "p999_ms": float("nan"),
            "max_ms": float("nan"),
        }
    return {
        "count": int(values.size),
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95.0)),
        "p99_ms": float(np.percentile(values, 99.0)),
        "p999_ms": float(np.percentile(values, 99.9)),
        "max_ms": float(np.max(values)),
    }


def _path_lengths(states: np.ndarray) -> tuple[float, float]:
    """Return (total, maximum per-agent) travelled path length in metres."""

    if states.shape[0] < 2:
        return 0.0, 0.0
    steps = np.linalg.norm(np.diff(states[:, :, :3], axis=0), axis=2)
    per_agent = steps.sum(axis=0)
    return float(per_agent.sum()), float(per_agent.max())


def _candidate_counts(result: Any) -> dict[str, int]:
    """Uniform candidate accounting across the incremental and synchronous arms.

    The two arms produce candidates by different mechanisms, so the derivation
    is stated explicitly rather than assumed comparable:

    * **Incremental** — one candidate is one aligned-handoff construction. Its
      outcome is recorded in ``coordinated_planner_attempts``: ``installed``
      accepts, and ``invalid``/``late``/``stale``/``handoff_rejected`` reject.
    * **Synchronous** — one candidate is one blocking full-plan construction at
      a sample. ``mission_action_plan_certified`` marks a valid construction and
      ``mission_action_admitted`` marks an installed one.
    """

    if bool(result.coordinated_incremental_planner_enabled):
        outcomes: dict[str, int] = {}
        for attempt in result.coordinated_planner_attempts:
            if attempt.outcome.startswith("suffix_reset"):
                continue
            outcomes[attempt.outcome] = outcomes.get(attempt.outcome, 0) + 1
        accepted = outcomes.get("installed", 0)
        rejected = sum(
            count for name, count in outcomes.items() if name != "installed"
        )
        return {
            "candidate_attempts": accepted + rejected,
            "candidate_accepted": accepted,
            "candidate_rejected": rejected,
            "candidate_rejected_invalid": outcomes.get("invalid", 0),
            "candidate_rejected_late": outcomes.get("late", 0),
            "candidate_rejected_stale": outcomes.get("stale", 0),
            "candidate_rejected_at_handoff": outcomes.get("handoff_rejected", 0),
            "candidate_rejected_timeout": 0,
        }
    built = np.asarray(result.backup_plan_build_ms, dtype=float) > 0.0
    certified = np.asarray(result.mission_action_plan_certified, dtype=bool)
    admitted = np.asarray(result.mission_action_admitted, dtype=bool)
    timeout = np.asarray(result.mission_action_planning_timeout, dtype=bool)
    attempts = int(np.count_nonzero(built))
    accepted = int(np.count_nonzero(admitted & built))
    return {
        "candidate_attempts": attempts,
        "candidate_accepted": accepted,
        "candidate_rejected": attempts - accepted,
        "candidate_rejected_invalid": int(
            np.count_nonzero(built & ~certified & ~timeout)
        ),
        "candidate_rejected_late": 0,
        "candidate_rejected_stale": 0,
        "candidate_rejected_at_handoff": 0,
        "candidate_rejected_timeout": int(np.count_nonzero(built & timeout)),
    }


def extended_metrics(
    result: Any,
    base: Mapping[str, float],
    *,
    threshold_ms: float = REPORTING_THRESHOLD_MS,
) -> dict[str, Any]:
    """Return the metrics the matched planning comparison reports."""

    dt = float(result.learning.dt)
    control_ms = np.asarray(result.safety_solve_ms, dtype=float)
    plan_ms = np.asarray(result.backup_plan_build_ms, dtype=float)
    available = np.asarray(result.backup_plan_available, dtype=bool)
    samples = int(control_ms.size)
    active_plan_ms = plan_ms[plan_ms > 0.0]
    total_path, max_path = _path_lengths(np.asarray(result.states, dtype=float))

    safe = (
        float(base["pairwise_violation_fraction"]) == 0.0
        and float(base["obstacle_violation_fraction"]) == 0.0
    )
    goals = float(base["all_goals_reached_5cm"]) == 1.0

    metrics: dict[str, Any] = {
        # --- completion -------------------------------------------------
        "control_samples": samples,
        "sample_period_s": dt,
        "task_completion": float(goals),
        "safe_plus_goal_completion": float(safe and goals),
        "waypoint_completion": float(base["all_waypoints_completed"]),
        "time_to_goal_s": float(base["completion_time_seconds"]),
        "total_path_length_m": total_path,
        "maximum_agent_path_length_m": max_path,
        # --- retained certified continuation ----------------------------
        "retained_backup_availability_fraction": float(
            base["backup_plan_availability_fraction"]
        ),
        "samples_without_certified_continuation": int(
            np.count_nonzero(~available)
        ),
        "time_without_certified_continuation_s": float(
            np.count_nonzero(~available) * dt
        ),
        # --- online computation -----------------------------------------
        "control_time": _quantiles(control_ms),
        "planning_work_per_sample": _quantiles(plan_ms),
        "planning_work_when_active": _quantiles(active_plan_ms),
        "planner_active_fraction": (
            float(np.count_nonzero(plan_ms > 0.0) / samples) if samples else 0.0
        ),
        "maximum_uninterrupted_planning_block_ms": (
            float(np.max(plan_ms)) if plan_ms.size else 0.0
        ),
        "startup_plan_ms": float(result.coordinated_startup_plan_ms),
        "reporting_threshold_ms": float(threshold_ms),
        "control_threshold_exceedances": int(
            np.count_nonzero(control_ms > threshold_ms)
        ),
        "control_threshold_exceedance_fraction": (
            float(np.count_nonzero(control_ms > threshold_ms) / samples)
            if samples
            else 0.0
        ),
        # --- planning work ----------------------------------------------
        "total_expansions": int(
            np.sum(np.asarray(result.coordinated_incremental_expansions, dtype=int))
        ),
        "maximum_expansions_per_sample": int(
            np.max(np.asarray(result.coordinated_incremental_expansions, dtype=int))
            if samples
            else 0
        ),
        "total_certified_plan_steps_constructed": int(
            np.sum(
                np.asarray(result.mission_candidate_plan_steps, dtype=int)
                * np.asarray(result.mission_action_plan_certified, dtype=bool)
            )
        ),
        "prefix_reuse_fraction": float(base["coordinated_prefix_reuse_fraction"]),
        # --- failure categories -----------------------------------------
        "failure_categories": failure_categories(base),
    }
    metrics.update(_candidate_counts(result))
    return metrics


def failure_categories(base: Mapping[str, float]) -> dict[str, bool]:
    """Classify a completed row into disjoint, reportable failure categories."""

    return {
        "safety_violation": bool(
            float(base["pairwise_violation_fraction"]) > 0.0
            or float(base["obstacle_violation_fraction"]) > 0.0
        ),
        "uncertified_fallback": bool(float(base["safety_fallback_fraction"]) > 0.0),
        "lost_certified_continuation": bool(
            float(base["backup_plan_availability_fraction"]) < 1.0
        ),
        "deadlock": bool(float(base["deadlock_detected"]) > 0.0),
        "goal_incomplete": bool(float(base["all_goals_reached_5cm"]) < 1.0),
        "waypoint_incomplete": bool(float(base["all_waypoints_completed"]) < 1.0),
        "actuation_magnitude_infeasible": bool(
            float(base["maximum_action_limit_ratio"]) > 1.0 + 1e-9
        ),
        "actuation_slew_infeasible": bool(
            float(base["maximum_action_slew_ratio"]) > 1.0 + 1e-9
        ),
    }


__all__ = [
    "REPORTING_THRESHOLD_MS",
    "extended_metrics",
    "failure_categories",
]
