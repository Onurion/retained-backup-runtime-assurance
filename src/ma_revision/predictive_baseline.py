"""A matched receding-horizon robust predictive baseline.

What this is
------------
The strongest predictive-safe comparator that the existing codebase supports
without changing the scientific problem: a **centralised receding-horizon robust
tube predictive controller with a terminal safe set**.

At each replanning instant it solves a finite-horizon problem from the *current*
measurement, subject to

* whole-interval ellipsoidal tube propagation under the declared bounded
  measurement and process uncertainty,
* whole-interval pairwise and obstacle geometry,
* the component velocity envelope,
* acceleration magnitude limits,
* acceleration **slew** limits, carried through the certificate rather than
  applied as after-the-fact clipping,
* termination in the robust invariant hover set,

applies the first command of the resulting plan, and re-solves. That is robust
tube MPC with a terminal safe set, expressed in the repository's own
certification stack.

Why the commitment horizon *is* the baseline
--------------------------------------------
In the frozen simulator, ``coordinated_prefix_steps`` is simultaneously the
length of the coordinated route prefix and the **replanning period**: the
execution loop rebuilds a candidate exactly when the certified prefix is
exhausted (``multi_uav.py:3556``). Shortening it to its minimum admissible value
of two samples therefore turns the same machinery into a receding-horizon
controller that re-solves the full robust problem every 40 ms, instead of
committing to a 0.5 s certified prefix.

This is the axis the comparison is about: **how long the controller commits to
an already-certified plan before re-solving from scratch.**

Documented mismatches
---------------------
Every one of these is a consequence of the frozen simulator, and none is hidden.

1. **Replanning period is two control samples (40 ms), not one.**
   ``simulate_multi_uav`` rejects ``coordinated_prefix_steps < 2``
   (``multi_uav.py:2912``), and the prefix length is the replan period. The
   baseline therefore re-solves at 25 Hz rather than 50 Hz. This makes the
   baseline slightly *less* aggressive a comparator than an ideal one-sample
   receding-horizon controller, and it is stated rather than glossed.

2. **Shared plan parameterisation and certification code.** The baseline uses
   the same affine-feedback plan structure, the same tube arithmetic and the
   same terminal certificate as the proposed architecture. This is deliberate:
   it maximises matching and isolates the architectural variable. It also means
   the comparison does **not** test an independently implemented, optimiser-based
   MPC, and no claim is made about one.

3. **The baseline inherits a retained fallback.** When a fresh solve does not
   produce an installable plan, the frozen execution loop shifts the retained
   certified suffix, and there is no switch to disable that. Fallback
   availability is therefore 1.0 by construction in *both* arms and cannot
   distinguish them. What can be measured, and is, is the counterfactual: how
   often a predictive controller *relying* on the fresh solve would have had no
   certified command at that sample. See :func:`counterfactual_uncertified_samples`.

4. **Episode durations are doubled for every arm.** The protected durations were
   chosen for the proposed controller, and a probe showed the receding-horizon
   variant reaching its goals roughly 1.7 times slower. Evaluating a slower
   baseline against a horizon tuned to the proposed method would truncate it
   unfairly, so every arm receives twice the protected duration.

5. **The measurement-conditioned suffix reset exists only in the incremental
   path.** It is therefore unavailable to the baseline. Rather than accept that
   as an uncontrolled difference, the campaign runs the proposed controller both
   with the reset (``P``, the deployed configuration) and without it
   (``P_NORESET``, exactly matched to the baseline on that axis).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


#: Minimum commitment horizon the frozen simulator admits, in control samples.
#: This is the receding-horizon limit reachable through the public interface.
RECEDING_HORIZON_PREFIX_STEPS = 2

#: Deployed control-period budget, in milliseconds.
DEPLOYED_DEADLINE_MS = 20.0

#: Effectively unbounded per-sample planning budget, so the baseline can never
#: be dismissed as starved of computation.
UNBOUNDED_BUDGET_MS = 1.0e6

#: Multiplier applied to the protected episode durations for every arm, so a
#: slower comparator is not truncated by a horizon tuned to the proposed method.
DURATION_MULTIPLIER = 2.0

#: Settings that must be identical in every arm of this comparison.
MATCHED_KEYS: tuple[str, ...] = (
    "successor_feasibility_enabled",
    "terminal_hover_backup_enabled",
    "coordinated_backup_enabled",
    "coordinated_terminal_guidance_slack",
    "coordinated_braking_gain",
    "safety_filter_kind",
)

#: Settings allowed to differ, and only these.
DIFFERENTIATING_KEYS: tuple[str, ...] = (
    "coordinated_prefix_steps",
    "coordinated_incremental_planner_enabled",
    "coordinated_planner_expansion_quota",
    "coordinated_handoff_lead_steps",
    "coordinated_measurement_tube_reset_enabled",
)


def _shared(controller: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "successor_feasibility_enabled": True,
        "terminal_hover_backup_enabled": True,
        "coordinated_backup_enabled": True,
        "coordinated_terminal_guidance_slack": float(
            controller["terminal_guidance_slack_m"]
        ),
        "coordinated_braking_gain": float(controller.get("braking_gain", 3.0)),
        "safety_filter_kind": "centralized",
    }


def arm_definitions(controller: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the simulate/learning keyword arguments for every arm."""

    shared = _shared(controller)
    prefix = int(controller["mission_prefix_steps"])
    quota = int(controller["expansion_quota_per_sample"])
    lead = int(controller["handoff_lead_steps"])
    margin = float(controller.get("hocbf_robust_margin", 0.01))

    proposed = dict(
        shared,
        coordinated_prefix_steps=prefix,
        coordinated_incremental_planner_enabled=True,
        coordinated_planner_expansion_quota=quota,
        coordinated_handoff_lead_steps=lead,
    )
    receding = dict(
        shared,
        coordinated_prefix_steps=RECEDING_HORIZON_PREFIX_STEPS,
        coordinated_incremental_planner_enabled=False,
        coordinated_measurement_tube_reset_enabled=False,
    )

    return {
        "P": {
            "label": "Proposed retained-backup architecture (deployed)",
            "family": "proposed",
            "simulate": dict(proposed, coordinated_measurement_tube_reset_enabled=True),
            "learning": {
                "hocbf_robust_margin": margin,
                "qp_deadline_ms": DEPLOYED_DEADLINE_MS,
            },
        },
        "P_NORESET": {
            "label": "Proposed architecture without the suffix reset",
            "family": "proposed",
            "simulate": dict(
                proposed, coordinated_measurement_tube_reset_enabled=False
            ),
            "learning": {
                "hocbf_robust_margin": margin,
                "qp_deadline_ms": DEPLOYED_DEADLINE_MS,
            },
        },
        "RH_RMPC": {
            "label": "Receding-horizon robust tube MPC, 20 ms budget",
            "family": "predictive",
            "simulate": receding,
            "learning": {
                "hocbf_robust_margin": margin,
                "qp_deadline_ms": DEPLOYED_DEADLINE_MS,
            },
        },
        "RH_RMPC_UNBOUNDED": {
            "label": "Receding-horizon robust tube MPC, unbounded budget",
            "family": "predictive",
            "simulate": receding,
            "learning": {
                "hocbf_robust_margin": margin,
                "qp_deadline_ms": UNBOUNDED_BUDGET_MS,
            },
        },
    }


def assert_arms_are_matched(arms: Mapping[str, Mapping[str, Any]]) -> None:
    """Fail if any arm differs outside the differentiating settings."""

    names = sorted(arms)
    if len(names) < 2:
        raise AssertionError("a matched comparison needs at least two arms")
    reference = arms[names[0]]["simulate"]
    for name in names[1:]:
        candidate = arms[name]["simulate"]
        for key in MATCHED_KEYS:
            if reference.get(key) != candidate.get(key):
                raise AssertionError(
                    f"arms {names[0]!r} and {name!r} disagree on {key!r}: "
                    f"{reference.get(key)!r} != {candidate.get(key)!r}"
                )
        extra = (set(reference) | set(candidate)) - set(MATCHED_KEYS) - set(
            DIFFERENTIATING_KEYS
        )
        if extra:
            raise AssertionError(
                f"arms {names[0]!r}/{name!r} carry unclassified settings {sorted(extra)}"
            )
    for name, arm in arms.items():
        if arm["family"] == "predictive":
            if arm["simulate"]["coordinated_prefix_steps"] != RECEDING_HORIZON_PREFIX_STEPS:
                raise AssertionError(
                    f"predictive arm {name!r} must commit for the minimum horizon"
                )
            if arm["simulate"]["coordinated_incremental_planner_enabled"]:
                raise AssertionError(
                    f"predictive arm {name!r} must re-solve, not build incrementally"
                )
        if arm["family"] == "proposed" and not arm["simulate"][
            "coordinated_incremental_planner_enabled"
        ]:
            raise AssertionError(f"proposed arm {name!r} must plan incrementally")


def counterfactual_uncertified_samples(result: Any) -> dict[str, int]:
    """Samples at which a fresh solve was attempted and did not install.

    This is the quantity the retained continuation actually buys. The frozen
    execution loop always shifts the retained suffix when a candidate is
    unavailable, so fallback availability is 1.0 in every arm and cannot
    distinguish them; a predictive controller *relying* on its fresh solve
    would instead have had no certified command at exactly these samples.

    ``backup_plan_shifted`` is deliberately **not** used: it also fires on
    samples where no solve was attempted because every cohort had finished,
    which is not a failure.

    **The interpretation is asymmetric, and must be reported that way.** For a
    predictive arm the quantity is the counterfactual described above, because a
    receding-horizon controller's certified command *is* the fresh solve. For the
    proposed architecture it is not: a rejected candidate is harmless by
    construction, since the retained certified suffix was never going to be
    replaced by it. The same integer therefore means "would have been
    uncertified" for the baseline and "a speculative candidate was correctly
    discarded" for the proposed method, and the analysis labels it accordingly
    rather than tabulating the two side by side as if they were comparable.
    """

    built = np.asarray(result.backup_plan_build_ms, dtype=float) > 0.0
    admitted = np.asarray(result.mission_action_admitted, dtype=bool)
    certified = np.asarray(result.mission_action_plan_certified, dtype=bool)
    timeout = np.asarray(result.mission_action_planning_timeout, dtype=bool)
    attempts = int(np.count_nonzero(built))
    installed = int(np.count_nonzero(built & admitted))
    return {
        "solve_attempts": attempts,
        "solves_installed": installed,
        "solves_not_installed": attempts - installed,
        "solves_timed_out": int(np.count_nonzero(built & timeout)),
        "solves_infeasible": int(np.count_nonzero(built & ~certified & ~timeout)),
        # Meaningful as a counterfactual only for a predictive arm; see the
        # asymmetry note in this function's docstring.
        "counterfactual_uncertified_samples": attempts - installed,
        "counterfactual_uncertified_fraction": (
            float((attempts - installed) / built.size) if built.size else 0.0
        ),
    }


MISMATCHES: tuple[str, ...] = (
    "Replanning period is two control samples (40 ms), not one: the frozen "
    "simulator rejects a commitment horizon below two samples, and the prefix "
    "length is the replanning period.",
    "The baseline shares the proposed method's plan parameterisation and "
    "certification code; it is not an independently implemented optimiser-based "
    "MPC, and no claim is made about one.",
    "The baseline inherits a retained fallback, because the frozen execution "
    "loop always shifts the retained suffix when a fresh candidate is "
    "unavailable and offers no switch to disable it. Fallback availability is "
    "therefore 1.0 by construction in both arms; the counterfactual is measured "
    "instead.",
    "Episode durations are doubled for every arm, because the protected "
    "durations were chosen for the proposed controller and a slower comparator "
    "would otherwise be truncated by a horizon tuned to its competitor.",
    "The measurement-conditioned suffix reset exists only in the incremental "
    "path, so the campaign runs the proposed controller both with it (P) and "
    "without it (P_NORESET) rather than leaving it as an uncontrolled "
    "difference.",
)


__all__ = [
    "DEPLOYED_DEADLINE_MS",
    "DIFFERENTIATING_KEYS",
    "DURATION_MULTIPLIER",
    "MATCHED_KEYS",
    "MISMATCHES",
    "RECEDING_HORIZON_PREFIX_STEPS",
    "UNBOUNDED_BUDGET_MS",
    "arm_definitions",
    "assert_arms_are_matched",
    "counterfactual_uncertified_samples",
]
