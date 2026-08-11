"""Deterministic analysis of the predictive-baseline comparison.

Reports the seven axes Analysis.pdf action 9 asks for — safety certification,
fallback availability, dense-scenario completion, deadline-tail behaviour,
computation, path efficiency and failure categories — plus the counterfactual
that fallback availability cannot show.

Usage
-----
    python analyze_predictive_baseline.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ma_revision.provenance import (  # noqa: E402
    assert_no_tier_mixing,
    campaign_directory,
    sha256_file,
    write_json_guarded,
)
from ma_revision.statistics import (  # noqa: E402
    case_proportion,
    describe,
    holm_adjust,
    paired_continuous_effect,
    paired_risk_difference,
)

CAMPAIGN = "predictive_baseline_v1"
TIER = "ablations"
REFERENCE_ARM = "P"
MANUSCRIPT_GENERATED = ROOT / "artifacts/generated"
REPORTED_ARMS = ("P", "P_NORESET", "RH_RMPC", "RH_RMPC_UNBOUNDED")


def _rows_by_arm(summary: dict) -> dict[str, dict[str, dict]]:
    grouped: dict[str, dict[str, dict]] = {}
    for row in summary["rows"]:
        grouped.setdefault(row["condition"], {})[row["case_id"]] = row
    return grouped


def _paired_case_ids(grouped: dict[str, dict[str, dict]]) -> list[str]:
    arms = sorted(grouped)
    if not arms:
        return []
    common = set(grouped[arms[0]])
    for arm in arms[1:]:
        common &= set(grouped[arm])
    return sorted(
        case_id
        for case_id in common
        if all(grouped[arm][case_id]["exception"] is None for arm in arms)
    )


def _arm_table(grouped: dict[str, dict[str, dict]], case_ids: list[str]) -> dict:
    table: dict[str, dict] = {}
    for arm, rows in sorted(grouped.items()):
        selected = [rows[case_id] for case_id in case_ids]
        extended = [row["extended"] for row in selected]
        samples = sum(item["control_samples"] for item in extended)
        counterfactual = [
            row.get("counterfactual", {}) for row in selected if row.get("counterfactual")
        ]
        dense = [
            row for row in selected if row["agents"] >= 6
        ]
        table[arm] = {
            "cases": len(selected),
            "exposure_control_samples": samples,
            # --- safety certification ------------------------------------
            "safe_plus_goal_completion": case_proportion(
                [item["safe_plus_goal_completion"] == 1.0 for item in extended],
                exposure_control_samples=samples,
            ).as_dict(),
            "cases_without_safety_violation": sum(
                1 for item in extended if not item["failure_categories"]["safety_violation"]
            ),
            "cases_without_uncertified_fallback": sum(
                1
                for item in extended
                if not item["failure_categories"]["uncertified_fallback"]
            ),
            # --- fallback availability ------------------------------------
            "retained_backup_always_available": case_proportion(
                [item["retained_backup_availability_fraction"] == 1.0 for item in extended],
                exposure_control_samples=samples,
            ).as_dict(),
            "total_time_without_certified_continuation_s": sum(
                item["time_without_certified_continuation_s"] for item in extended
            ),
            # --- the counterfactual fallback availability cannot show ------
            "family": selected[0].get("family", "unknown") if selected else "unknown",
            "solve_attempts_total": sum(
                item.get("solve_attempts", 0) for item in counterfactual
            ),
            "candidate_rejections_total": sum(
                item.get("solves_not_installed", 0) for item in counterfactual
            ),
            # Only a counterfactual for a predictive arm: its certified command
            # *is* the fresh solve. For the proposed architecture a rejected
            # candidate is harmless by construction, so the same integer does not
            # mean the same thing and is not reported as if it did.
            "counterfactual_uncertified_samples_total": (
                sum(
                    item.get("counterfactual_uncertified_samples", 0)
                    for item in counterfactual
                )
                if (selected and selected[0].get("family") == "predictive")
                else None
            ),
            "counterfactual_uncertified_fraction": describe(
                [item.get("counterfactual_uncertified_fraction", 0.0) for item in counterfactual]
            ),
            "solves_timed_out_total": sum(
                item.get("solves_timed_out", 0) for item in counterfactual
            ),
            "solves_infeasible_total": sum(
                item.get("solves_infeasible", 0) for item in counterfactual
            ),
            # --- dense-scenario completion --------------------------------
            "dense_cases": len(dense),
            "dense_safe_plus_goal": sum(
                row["extended"]["safe_plus_goal_completion"] for row in dense
            ),
            # --- deadline tail --------------------------------------------
            "case_p99_control_ms": describe(
                [item["control_time"]["p99_ms"] for item in extended]
            ),
            "case_max_control_ms": describe(
                [item["control_time"]["max_ms"] for item in extended]
            ),
            "control_threshold_exceedances_total": sum(
                item["control_threshold_exceedances"] for item in extended
            ),
            "cases_with_threshold_exceedance": sum(
                1 for item in extended if item["control_threshold_exceedances"] > 0
            ),
            # --- computation ----------------------------------------------
            "planner_active_fraction": describe(
                [item["planner_active_fraction"] for item in extended]
            ),
            "case_median_planning_work_when_active_ms": describe(
                [item["planning_work_when_active"]["median_ms"] for item in extended]
            ),
            "case_total_planning_work_ms": describe(
                [
                    item["planning_work_per_sample"]["mean_ms"]
                    * item["control_samples"]
                    for item in extended
                ]
            ),
            "case_max_planning_block_ms": describe(
                [item["maximum_uninterrupted_planning_block_ms"] for item in extended]
            ),
            "startup_plan_ms": describe([item["startup_plan_ms"] for item in extended]),
            # --- path efficiency ------------------------------------------
            "time_to_goal_s": describe([item["time_to_goal_s"] for item in extended]),
            "total_path_length_m": describe(
                [item["total_path_length_m"] for item in extended]
            ),
        }
    return table


def _failure_table(grouped: dict[str, dict[str, dict]], case_ids: list[str]) -> dict:
    categories = [
        "safety_violation",
        "uncertified_fallback",
        "lost_certified_continuation",
        "deadlock",
        "goal_incomplete",
        "waypoint_incomplete",
        "actuation_magnitude_infeasible",
        "actuation_slew_infeasible",
    ]
    table: dict[str, dict] = {}
    for arm, rows in sorted(grouped.items()):
        counts = {name: 0 for name in categories}
        counts["simulator_exception"] = 0
        for case_id, row in sorted(rows.items()):
            if row["exception"] is not None:
                counts["simulator_exception"] += 1
                continue
            if case_id not in case_ids:
                continue
            for name, flagged in row["extended"]["failure_categories"].items():
                if flagged:
                    counts[name] += 1
        table[arm] = counts
    return table


def _paired_effects(grouped: dict[str, dict[str, dict]], case_ids: list[str]) -> dict:
    if REFERENCE_ARM not in grouped:
        return {}
    effects: dict[str, dict] = {}
    pvalues: list[tuple[str, float]] = []
    reference = [grouped[REFERENCE_ARM][case_id] for case_id in case_ids]
    for arm in sorted(grouped):
        if arm == REFERENCE_ARM:
            continue
        other = [grouped[arm][case_id] for case_id in case_ids]
        entry = {
            "comparison": f"{REFERENCE_ARM} minus {arm}",
            "safe_plus_goal_completion": paired_risk_difference(
                [row["extended"]["safe_plus_goal_completion"] == 1.0 for row in reference],
                [row["extended"]["safe_plus_goal_completion"] == 1.0 for row in other],
            ),
            "case_p99_control_ms": paired_continuous_effect(
                [row["extended"]["control_time"]["p99_ms"] for row in reference],
                [row["extended"]["control_time"]["p99_ms"] for row in other],
            ),
            "case_max_control_ms": paired_continuous_effect(
                [row["extended"]["control_time"]["max_ms"] for row in reference],
                [row["extended"]["control_time"]["max_ms"] for row in other],
            ),
            "total_planning_work_ms": paired_continuous_effect(
                [
                    row["extended"]["planning_work_per_sample"]["mean_ms"]
                    * row["extended"]["control_samples"]
                    for row in reference
                ],
                [
                    row["extended"]["planning_work_per_sample"]["mean_ms"]
                    * row["extended"]["control_samples"]
                    for row in other
                ],
            ),
            "time_to_goal_s": paired_continuous_effect(
                [row["extended"]["time_to_goal_s"] for row in reference],
                [row["extended"]["time_to_goal_s"] for row in other],
            ),
            "total_path_length_m": paired_continuous_effect(
                [row["extended"]["total_path_length_m"] for row in reference],
                [row["extended"]["total_path_length_m"] for row in other],
            ),
        }
        for metric in (
            "case_p99_control_ms",
            "case_max_control_ms",
            "total_planning_work_ms",
            "time_to_goal_s",
            "total_path_length_m",
        ):
            pvalue = entry[metric].get("wilcoxon_p")
            if pvalue is not None:
                pvalues.append((f"{arm}:{metric}", pvalue))
        effects[arm] = entry
    effects["holm_adjusted_p"] = holm_adjust(pvalues)
    return effects


def _latex(analysis: dict) -> str:
    arms = analysis["arms"]
    present = [name for name in REPORTED_ARMS if name in arms]
    lines = [
        "% Generated by analyze_predictive_baseline.py. Do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\emph{Internal scheduling ablation, not an external "
        r"predictive-control implementation.} The proposed retained-backup "
        r"architecture against a matched "
        r"receding-horizon robust tube predictive controller with a terminal safe "
        r"set, built on the same certificate and planner. "
        r"Every arm enforces the same whole-interval tube, geometry, velocity, "
        r"acceleration-magnitude and command-slew certification; the arms differ in "
        r"how long the controller commits to an already-certified plan before "
        r"re-solving. Durations are doubled for every arm so the slower comparator "
        r"is not truncated. $\dagger$: defined only for a predictive arm, whose "
        r"certified command is the fresh solve; for the proposed architecture a "
        r"discarded candidate is harmless by construction and the quantity does "
        r"not have the same meaning. "
        r"Unavoidable mismatches are listed in the text.}",
        r"\label{tab:predictive}",
        r"\footnotesize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l" + "r" * len(present) + r"@{}}",
        r"\toprule",
        "Metric & " + " & ".join(name.replace("_", r"\_") for name in present) + r"\\",
        r"\midrule",
    ]

    def row(label: str, extract) -> None:
        cells = [extract(arms[name]) for name in present]
        lines.append(f"{label} & " + " & ".join(cells) + r"\\")

    row("Cases", lambda a: str(a["cases"]))
    row(
        "Safe + goal completion",
        lambda a: f"{a['safe_plus_goal_completion']['successes']}/{a['safe_plus_goal_completion']['cases']}",
    )
    row(
        "Dense (N$\\geq$6) safe + goal",
        lambda a: f"{a['dense_safe_plus_goal']:.0f}/{a['dense_cases']}",
    )
    row("Cases with no safety violation", lambda a: f"{a['cases_without_safety_violation']}/{a['cases']}")
    row(
        "Cases with no uncertified fallback",
        lambda a: f"{a['cases_without_uncertified_fallback']}/{a['cases']}",
    )
    row(
        "Certified continuation always available",
        lambda a: f"{a['retained_backup_always_available']['successes']}/{a['retained_backup_always_available']['cases']}",
    )
    row("Plan constructions attempted", lambda a: str(a["solve_attempts_total"]))
    row("Constructions not installed", lambda a: str(a["candidate_rejections_total"]))
    row(
        "Counterfactual uncertified samples$^{\\dagger}$",
        lambda a: (
            str(a["counterfactual_uncertified_samples_total"])
            if a["counterfactual_uncertified_samples_total"] is not None
            else "n/a"
        ),
    )
    row("\\quad of which timed out", lambda a: str(a["solves_timed_out_total"]))
    row("\\quad of which infeasible", lambda a: str(a["solves_infeasible_total"]))
    row(
        "Median case p99 control time (ms)",
        lambda a: f"{a['case_p99_control_ms']['median']:.3f}",
    )
    row(
        "Worst single control sample (ms)",
        lambda a: f"{a['case_max_control_ms']['max']:.3f}",
    )
    row(
        "Control samples above 20~ms",
        lambda a: f"{a['control_threshold_exceedances_total']}",
    )
    row(
        "Planner-active fraction (median)",
        lambda a: f"{a['planner_active_fraction']['median']:.3f}",
    )
    row(
        "Total planning work per case (ms, median)",
        lambda a: f"{a['case_total_planning_work_ms']['median']:.1f}",
    )
    row(
        "Median time to goal (s)",
        lambda a: f"{a['time_to_goal_s']['median']:.2f}",
    )
    row(
        "Median total path length (m)",
        lambda a: f"{a['total_path_length_m']['median']:.2f}",
    )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
    lines.append(_latex_verdict(analysis, present))
    return "\n".join(lines) + "\n"


def _latex_verdict(analysis: dict, present: list[str]) -> str:
    """Apply the pre-registered interpretation rules to the observed data."""

    arms = analysis["arms"]
    effects = analysis["paired_effects"]
    reference = arms.get(REFERENCE_ARM)
    predictive = [name for name in present if name.startswith("RH_RMPC")]
    if reference is None or not predictive:
        return "No predictive arm was executed, so no comparison is reported."

    def pretty(names):
        return ", ".join(name.replace("_", r"\_") for name in names)

    def favours_reference(name: str, metric: str) -> bool:
        item = effects[name][metric]
        return item["ci_lower"] < 0.0 and item["ci_upper"] < 0.0

    def favours_other(name: str, metric: str) -> bool:
        item = effects[name][metric]
        return item["ci_lower"] > 0.0 and item["ci_upper"] > 0.0

    sentences: list[str] = []

    completion_equal = all(
        arms[name]["safe_plus_goal_completion"]["successes"]
        == reference["safe_plus_goal_completion"]["successes"]
        for name in predictive
    )
    if completion_equal:
        sentences.append(
            "The predictive baseline matches the proposed architecture on "
            "safe-and-goal completion, so no completion advantage is claimed over it."
        )
    else:
        better = [
            name
            for name in predictive
            if reference["safe_plus_goal_completion"]["successes"]
            > arms[name]["safe_plus_goal_completion"]["successes"]
        ]
        worse = [
            name
            for name in predictive
            if reference["safe_plus_goal_completion"]["successes"]
            < arms[name]["safe_plus_goal_completion"]["successes"]
        ]
        if better:
            sentences.append(
                "The proposed architecture completed more cases than "
                + pretty(better)
                + "."
            )
        if worse:
            sentences.append(
                "The predictive baseline completed more cases than the proposed "
                "architecture (" + pretty(worse) + "); this result is retained."
            )

    unsafe = [
        name
        for name in present
        if arms[name]["cases_without_safety_violation"] < arms[name]["cases"]
    ]
    if not unsafe:
        sentences.append(
            "No arm produced a true-state safety violation or an uncertified "
            "fallback: with the same certification stack, both architectures are "
            "safe, and the comparison is about cost and continuity rather than "
            "about safety."
        )

    counterfactual = {
        name: arms[name]["counterfactual_uncertified_samples_total"]
        for name in predictive
        if arms[name]["counterfactual_uncertified_samples_total"] is not None
    }
    if counterfactual:
        detail = ", ".join(
            f"{name.replace('_', chr(92) + '_')}: {value}"
            for name, value in counterfactual.items()
        )
        if any(value > 0 for value in counterfactual.values()):
            sentences.append(
                "Retained-fallback availability is 1.0 in every arm by construction "
                "and cannot separate them, because the frozen execution loop always "
                "shifts the retained suffix. The counterfactual can: the number of "
                "samples at which the baseline's fresh solve was attempted and did "
                "not install, and at which a receding-horizon controller relying on "
                f"that solve would therefore have had no certified command, is {detail}. "
                "The corresponding count for the proposed architecture is not a "
                "counterfactual of the same kind and is not compared: a discarded "
                "speculative candidate never threatens its certified continuation."
            )
        else:
            sentences.append(
                "Every one of the baseline's fresh solves installed successfully "
                f"({detail}), so on this holdout a receding-horizon controller would "
                "not have been left without a certified command. That is a result in "
                "the baseline's favour and is reported as such; the architectural "
                "argument for retaining a continuation rests on what happens when a "
                "solve does not complete, which these cases did not exercise."
            )

    work_costlier = [
        name for name in predictive if name in effects and favours_reference(name, "total_planning_work_ms")
    ]
    work_cheaper = [
        name for name in predictive if name in effects and favours_other(name, "total_planning_work_ms")
    ]
    if work_costlier:
        sentences.append(
            "Re-solving on the shortest admissible commitment costs more total "
            "planning work than committing to a certified prefix ("
            + pretty(work_costlier)
            + ", whole interval below zero)."
        )
    if work_cheaper:
        sentences.append(
            "The predictive baseline used less total planning work than the proposed "
            "architecture (" + pretty(work_cheaper) + "); this result is retained."
        )

    slower = [
        name for name in predictive if name in effects and favours_reference(name, "time_to_goal_s")
    ]
    faster = [
        name for name in predictive if name in effects and favours_other(name, "time_to_goal_s")
    ]
    if slower:
        sentences.append(
            "The proposed architecture reached its goals sooner than "
            + pretty(slower)
            + "."
        )
    if faster:
        sentences.append(
            "The predictive baseline reached its goals sooner than the proposed "
            "architecture (" + pretty(faster) + "); this result is retained and is "
            "the price of committing to a certified prefix."
        )

    sentences.append(
        "A direction is claimed only where the whole 95\\% paired interval excludes "
        "zero. The baseline is not an independently implemented optimiser-based MPC: "
        "it deliberately shares the proposed method's certification stack so that the "
        "commitment horizon is the only substantive difference, and its remaining "
        "mismatches are stated explicitly."
    )
    return " ".join(sentences)


def _markdown(analysis: dict) -> str:
    lines = ["# Proposed architecture versus a receding-horizon robust predictive baseline\n"]
    lines.append(
        f"Campaign `{analysis['protocol']}`, tier `{analysis['tier']}`, "
        f"{analysis['paired_case_count']} paired cases.\n"
    )
    lines.append("\n## Documented mismatches\n")
    for mismatch in analysis["documented_mismatches"]:
        lines.append(f"- {mismatch}")
    lines.append("\n## Comparison\n")
    arms = analysis["arms"]
    present = [name for name in REPORTED_ARMS if name in arms]
    lines.append("| Metric | " + " | ".join(present) + " |")
    lines.append("| ---- " + "| ---- " * len(present) + "|")

    def row(label, extract):
        lines.append(
            f"| {label} | " + " | ".join(extract(arms[name]) for name in present) + " |"
        )

    row("Cases", lambda a: str(a["cases"]))
    row(
        "Safe + goal",
        lambda a: f"{a['safe_plus_goal_completion']['successes']}/{a['safe_plus_goal_completion']['cases']}",
    )
    row("Dense safe + goal", lambda a: f"{a['dense_safe_plus_goal']:.0f}/{a['dense_cases']}")
    row("Plan constructions attempted", lambda a: str(a["solve_attempts_total"]))
    row("Constructions not installed", lambda a: str(a["candidate_rejections_total"]))
    row(
        "Counterfactual uncertified samples (predictive arms only)",
        lambda a: (
            str(a["counterfactual_uncertified_samples_total"])
            if a["counterfactual_uncertified_samples_total"] is not None
            else "n/a by design",
        )[0],
    )
    row("Median case p99 (ms)", lambda a: f"{a['case_p99_control_ms']['median']:.3f}")
    row("Worst sample (ms)", lambda a: f"{a['case_max_control_ms']['max']:.3f}")
    row("Samples > 20 ms", lambda a: str(a["control_threshold_exceedances_total"]))
    row("Planner-active fraction", lambda a: f"{a['planner_active_fraction']['median']:.3f}")
    row(
        "Total planning work (ms, median)",
        lambda a: f"{a['case_total_planning_work_ms']['median']:.1f}",
    )
    row("Time to goal (s, median)", lambda a: f"{a['time_to_goal_s']['median']:.2f}")
    row("Path length (m, median)", lambda a: f"{a['total_path_length_m']['median']:.2f}")

    lines.append("\n## Failure categories (case counts)\n")
    failure = analysis["failure_categories"]
    names = sorted({name for counts in failure.values() for name in counts})
    lines.append("| Category | " + " | ".join(present) + " |")
    lines.append("| ---- " + "| ---- " * len(present) + "|")
    for name in names:
        lines.append(
            f"| {name} | " + " | ".join(str(failure[arm].get(name, 0)) for arm in present) + " |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default=CAMPAIGN)
    arguments = parser.parse_args(argv)

    directory = campaign_directory(TIER, arguments.campaign, create=False)
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tier = assert_no_tier_mixing(
        [(str(summary_path), summary)], claim="predictive-baseline comparison"
    )

    grouped = _rows_by_arm(summary)
    case_ids = _paired_case_ids(grouped)
    analysis = {
        "protocol": summary["protocol"],
        "tier": tier,
        "status": summary.get("status"),
        "source_summary": str(summary_path.relative_to(ROOT)).replace("\\", "/"),
        "source_summary_sha256": sha256_file(summary_path),
        "provenance": summary["provenance"],
        "baseline_selection": summary["baseline_selection"],
        "documented_mismatches": summary["documented_mismatches"],
        "paired_case_count": len(case_ids),
        "paired_case_ids": case_ids,
        "route_generation": summary["route_generation_summary"],
        "arms": _arm_table(grouped, case_ids),
        "failure_categories": _failure_table(grouped, case_ids),
        "paired_effects": _paired_effects(grouped, case_ids),
    }
    write_json_guarded(directory / "analysis.json", analysis)
    (directory / "comparison_table.md").write_text(
        _markdown(analysis), encoding="utf-8", newline="\n"
    )
    MANUSCRIPT_GENERATED.mkdir(parents=True, exist_ok=True)
    (MANUSCRIPT_GENERATED / "predictive_baseline.tex").write_text(
        _latex(analysis), encoding="utf-8", newline="\n"
    )
    print(f"wrote {directory / 'analysis.json'}")
    print(f"wrote {directory / 'comparison_table.md'}")
    print(f"wrote {MANUSCRIPT_GENERATED / 'predictive_baseline.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
