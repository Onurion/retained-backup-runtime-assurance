"""Matched incremental and synchronous coordinated-planning protocols.

Why the previous comparison was invalid
---------------------------------------
In the protected campaign the synchronous ablation ``A_SYNC`` was built by
``_proposed_kwargs(config, incremental=False)``
(``run_wp2_manuscript_protected.py:463``).  That helper drops the incremental
quota and lead but still sets ``coordinated_measurement_tube_reset_enabled=True``,
and ``simulate_multi_uav`` rejects that combination before any simulation runs
(``multi_uav.py:2916``: *"measurement tube reset requires incremental
planning"*).  All 12 rows therefore raised ``ValueError`` and produced no
executable evidence.  The frozen campaign is not repaired or rerun; this module
defines a valid replacement that is executed on a fresh holdout instead.

The matched design
------------------
The measurement-conditioned suffix reset is an incremental-only repair, so it is
disabled in **every** arm of the matched comparison.  Everything else is shared:
dynamics, routes, scenarios, initial states, control period, uncertainty,
magnitude and slew limits, planning horizon, certification rules, solver
settings, compute environment and metrics.  The only difference is *when* the
equivalent candidate plan is computed:

``I``
    Incremental. Planning is spread across control samples at no more than
    ``expansion_quota`` retained horizon expansions per sample, while the
    retained certified suffix stays executable and is installed only at the
    exact future state/action handoff.

``S_DEADLINE``
    Synchronous, deployable. When the certified coordinated prefix is exhausted
    the equivalent full candidate plan is built in one blocking call at the
    current measurement, inside the same 20 ms control period the deployed
    system uses. A construction that does not finish in the remaining budget is
    abandoned and the retained suffix shifts.

``S_BLOCKING``
    Synchronous, strongest form. Identical to ``S_DEADLINE`` except that the
    per-sample planning budget is effectively unbounded, so the construction is
    never abandoned for lack of time. This deliberately removes the obvious
    "the synchronous baseline was starved of compute" objection: it can always
    finish, and the price is measured as uninterrupted blocking time.

``P_REFERENCE`` reproduces the deployed proposed controller (incremental with
the reset enabled). It is reported separately and is explicitly **not** part of
the matched pair, because the reset has no synchronous counterpart.
"""

from __future__ import annotations

from typing import Any, Mapping


#: An effectively unbounded per-sample planning budget, in milliseconds.  The
#: frozen simulator derives the synchronous planning budget from
#: ``LearningParams.qp_deadline_ms``; raising it is how the blocking protocol is
#: expressed without editing ``src/ma_isrl``.  Deadline exceedances are then
#: recomputed in post-processing against the declared 20 ms reporting threshold,
#: identically for every arm.
UNBOUNDED_BUDGET_MS = 1.0e6

#: Declared control period budget of the deployed system, in milliseconds.
DEPLOYED_DEADLINE_MS = 20.0

#: Settings that must be identical in every arm of the matched comparison.
MATCHED_KEYS: tuple[str, ...] = (
    "successor_feasibility_enabled",
    "terminal_hover_backup_enabled",
    "coordinated_backup_enabled",
    "coordinated_prefix_steps",
    "coordinated_terminal_guidance_slack",
    "coordinated_braking_gain",
    "coordinated_measurement_tube_reset_enabled",
    "safety_filter_kind",
)

#: Settings that are allowed to differ, and only these.
DIFFERENTIATING_KEYS: tuple[str, ...] = (
    "coordinated_incremental_planner_enabled",
    "coordinated_planner_expansion_quota",
    "coordinated_handoff_lead_steps",
)


def _shared(controller: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "successor_feasibility_enabled": True,
        "terminal_hover_backup_enabled": True,
        "coordinated_backup_enabled": True,
        "coordinated_prefix_steps": int(controller["mission_prefix_steps"]),
        "coordinated_terminal_guidance_slack": float(
            controller["terminal_guidance_slack_m"]
        ),
        "coordinated_braking_gain": float(controller.get("braking_gain", 3.0)),
        "coordinated_measurement_tube_reset_enabled": False,
        "safety_filter_kind": "centralized",
    }


def arm_definitions(controller: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the simulate/learning keyword arguments for every arm."""

    shared = _shared(controller)
    quota = int(controller["expansion_quota_per_sample"])
    lead = int(controller["handoff_lead_steps"])
    hocbf_margin = float(controller.get("hocbf_robust_margin", 0.01))

    incremental = dict(
        shared,
        coordinated_incremental_planner_enabled=True,
        coordinated_planner_expansion_quota=quota,
        coordinated_handoff_lead_steps=lead,
    )
    synchronous = dict(shared, coordinated_incremental_planner_enabled=False)

    return {
        "I": {
            "label": "Incremental (retained, quota-bounded)",
            "matched": True,
            "simulate": incremental,
            "learning": {
                "hocbf_robust_margin": hocbf_margin,
                "qp_deadline_ms": DEPLOYED_DEADLINE_MS,
            },
        },
        "I_UNBOUNDED": {
            "label": "Incremental, unbounded deadline bookkeeping (identity check)",
            "matched": True,
            "simulate": incremental,
            "learning": {
                "hocbf_robust_margin": hocbf_margin,
                "qp_deadline_ms": UNBOUNDED_BUDGET_MS,
            },
        },
        "S_DEADLINE": {
            "label": "Synchronous, 20 ms control-period budget",
            "matched": True,
            "simulate": synchronous,
            "learning": {
                "hocbf_robust_margin": hocbf_margin,
                "qp_deadline_ms": DEPLOYED_DEADLINE_MS,
            },
        },
        "S_BLOCKING": {
            "label": "Synchronous, blocking until the plan completes",
            "matched": True,
            "simulate": synchronous,
            "learning": {
                "hocbf_robust_margin": hocbf_margin,
                "qp_deadline_ms": UNBOUNDED_BUDGET_MS,
            },
        },
        "P_REFERENCE": {
            "label": "Deployed proposed controller (incremental + suffix reset)",
            "matched": False,
            "simulate": dict(
                incremental, coordinated_measurement_tube_reset_enabled=True
            ),
            "learning": {
                "hocbf_robust_margin": hocbf_margin,
                "qp_deadline_ms": DEPLOYED_DEADLINE_MS,
            },
        },
    }


def matched_arm_ids(arms: Mapping[str, Mapping[str, Any]]) -> tuple[str, ...]:
    return tuple(sorted(name for name, arm in arms.items() if arm["matched"]))


def assert_arms_are_matched(arms: Mapping[str, Mapping[str, Any]]) -> None:
    """Fail if any matched arm differs outside the differentiating settings.

    This is the executable form of the fairness requirement: the incremental and
    synchronous variants must share every applicable setting, and the only
    permitted differences are when planning work is done.
    """

    matched = matched_arm_ids(arms)
    if len(matched) < 2:
        raise AssertionError("a matched comparison needs at least two matched arms")
    reference = arms[matched[0]]["simulate"]
    for name in matched[1:]:
        candidate = arms[name]["simulate"]
        for key in MATCHED_KEYS:
            if reference.get(key) != candidate.get(key):
                raise AssertionError(
                    f"matched arms {matched[0]!r} and {name!r} disagree on {key!r}: "
                    f"{reference.get(key)!r} != {candidate.get(key)!r}"
                )
        extra = (set(reference) | set(candidate)) - set(MATCHED_KEYS) - set(
            DIFFERENTIATING_KEYS
        )
        if extra:
            raise AssertionError(
                f"arms {matched[0]!r}/{name!r} carry unclassified settings {sorted(extra)}"
            )
    for name in matched:
        if arms[name]["simulate"]["coordinated_measurement_tube_reset_enabled"]:
            raise AssertionError(
                f"matched arm {name!r} enables the incremental-only suffix reset; "
                "this is exactly the defect that invalidated the protected A_SYNC rows"
            )


__all__ = [
    "DEPLOYED_DEADLINE_MS",
    "DIFFERENTIATING_KEYS",
    "MATCHED_KEYS",
    "UNBOUNDED_BUDGET_MS",
    "arm_definitions",
    "assert_arms_are_matched",
    "matched_arm_ids",
]
