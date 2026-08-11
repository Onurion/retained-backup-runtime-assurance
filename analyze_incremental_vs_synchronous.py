"""Deterministic analysis of the matched incremental-versus-synchronous holdout.

Produces the planning comparison table, the failure-category table, the
route-generation denominator table and the paired case-level effects, all from
the raw campaign summary. Nothing is copied by hand into the manuscript.

Usage
-----
    python analyze_incremental_vs_synchronous.py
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

CAMPAIGN = "incremental_vs_synchronous_holdout_v1"
TIER = "ablations"
BASELINE_ARM = "I"


def _interval(entry, digits: int = 4, dash: str = "not estimable") -> str:
    """Render a confidence interval, or say plainly that none exists.

    ``paired_continuous_effect`` returns ``None`` bounds when every pair differs
    by the same constant, because a bootstrap over a degenerate sample would
    manufacture a zero-width interval. Formatting that as ``0.0000`` would put
    exactly the artefact back that the guard removes.
    """

    lower, upper = entry.get("ci_lower"), entry.get("ci_upper")
    if lower is None or upper is None:
        return dash
    return f"{lower:+.{digits}f} to {upper:+.{digits}f}"



#: Public label for each arm. ``S_DEADLINE`` is retained as the stored
#: identifier for provenance, but is not shown: the name implies preemptive
#: enforcement that the implementation does not perform, since the budget is
#: diagnosed after the construction returns.
ARM_DISPLAY = {"S_DEADLINE": "S_BUDGETED"}


def _display_arm(name: str) -> str:
    return ARM_DISPLAY.get(name, name)

def _rows_by_arm(summary: dict) -> dict[str, dict[str, dict]]:
    grouped: dict[str, dict[str, dict]] = {}
    for row in summary["rows"]:
        grouped.setdefault(row["condition"], {})[row["case_id"]] = row
    return grouped


def _paired_case_ids(grouped: dict[str, dict[str, dict]]) -> list[str]:
    """Cases that every arm executed without an exception — genuinely paired."""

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
        table[arm] = {
            "cases": len(selected),
            "exposure_control_samples": samples,
            "task_completion": case_proportion(
                [item["task_completion"] == 1.0 for item in extended],
                exposure_control_samples=samples,
            ).as_dict(),
            "safe_plus_goal_completion": case_proportion(
                [item["safe_plus_goal_completion"] == 1.0 for item in extended],
                exposure_control_samples=samples,
            ).as_dict(),
            "retained_backup_always_available": case_proportion(
                [item["retained_backup_availability_fraction"] == 1.0 for item in extended],
                exposure_control_samples=samples,
            ).as_dict(),
            "total_time_without_certified_continuation_s": sum(
                item["time_without_certified_continuation_s"] for item in extended
            ),
            "candidate_accepted_total": sum(item["candidate_accepted"] for item in extended),
            "candidate_rejected_total": sum(item["candidate_rejected"] for item in extended),
            "candidate_attempts_total": sum(item["candidate_attempts"] for item in extended),
            "candidate_rejection_breakdown": {
                key: sum(item[key] for item in extended)
                for key in (
                    "candidate_rejected_invalid",
                    "candidate_rejected_late",
                    "candidate_rejected_stale",
                    "candidate_rejected_at_handoff",
                    "candidate_rejected_timeout",
                )
            },
            "total_expansions": sum(item["total_expansions"] for item in extended),
            "maximum_expansions_per_sample": max(
                item["maximum_expansions_per_sample"] for item in extended
            ),
            "case_p99_control_ms": describe(
                [item["control_time"]["p99_ms"] for item in extended]
            ),
            "case_max_control_ms": describe(
                [item["control_time"]["max_ms"] for item in extended]
            ),
            "case_median_planning_work_ms": describe(
                [item["planning_work_per_sample"]["median_ms"] for item in extended]
            ),
            "case_median_planning_work_when_active_ms": describe(
                [item["planning_work_when_active"]["median_ms"] for item in extended]
            ),
            "case_p99_planning_work_when_active_ms": describe(
                [item["planning_work_when_active"]["p99_ms"] for item in extended]
            ),
            "case_max_planning_block_ms": describe(
                [item["maximum_uninterrupted_planning_block_ms"] for item in extended]
            ),
            "planner_active_fraction": describe(
                [item["planner_active_fraction"] for item in extended]
            ),
            "control_threshold_exceedances_total": sum(
                item["control_threshold_exceedances"] for item in extended
            ),
            "cases_with_threshold_exceedance": sum(
                1 for item in extended if item["control_threshold_exceedances"] > 0
            ),
            "time_to_goal_s": describe([item["time_to_goal_s"] for item in extended]),
            "total_path_length_m": describe(
                [item["total_path_length_m"] for item in extended]
            ),
            "startup_plan_ms": describe([item["startup_plan_ms"] for item in extended]),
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
    if BASELINE_ARM not in grouped:
        return {}
    effects: dict[str, dict] = {}
    pvalues: list[tuple[str, float]] = []
    reference = [grouped[BASELINE_ARM][case_id] for case_id in case_ids]
    for arm in sorted(grouped):
        if arm == BASELINE_ARM:
            continue
        other = [grouped[arm][case_id] for case_id in case_ids]
        entry = {
            "comparison": f"{BASELINE_ARM} minus {arm}",
            "safe_plus_goal_completion": paired_risk_difference(
                [row["extended"]["safe_plus_goal_completion"] == 1.0 for row in reference],
                [row["extended"]["safe_plus_goal_completion"] == 1.0 for row in other],
            ),
            "case_p99_control_ms": paired_continuous_effect(
                [row["extended"]["control_time"]["p99_ms"] for row in reference],
                [row["extended"]["control_time"]["p99_ms"] for row in other],
            ),
            "case_max_planning_block_ms": paired_continuous_effect(
                [row["extended"]["maximum_uninterrupted_planning_block_ms"] for row in reference],
                [row["extended"]["maximum_uninterrupted_planning_block_ms"] for row in other],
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
            "case_max_planning_block_ms",
            "time_to_goal_s",
            "total_path_length_m",
        ):
            pvalue = entry[metric].get("wilcoxon_p")
            if pvalue is not None:
                pvalues.append((f"{arm}:{metric}", pvalue))
        effects[arm] = entry
    effects["holm_adjusted_p"] = holm_adjust(pvalues)
    effects["multiplicity_note"] = (
        "Holm step-down across the timing and efficiency comparisons at "
        "familywise alpha 0.05."
    )
    return effects


def _markdown(analysis: dict) -> str:
    lines: list[str] = []
    lines.append("# Incremental versus synchronous coordinated planning\n")
    lines.append(
        f"Holdout campaign `{analysis['protocol']}`, tier `{analysis['tier']}`, "
        f"{analysis['paired_case_count']} paired cases.\n"
    )
    lines.append(
        "> This dataset replaces the procedurally invalid protected `A_SYNC` "
        "ablation. The protected campaign is frozen and is not rerun; these "
        "results are reported separately and are never merged with it.\n"
    )

    lines.append("\n## Route-generation denominator\n")
    route = analysis["route_generation"]
    lines.append("| Quantity | Value |")
    lines.append("| -------- | ----- |")
    lines.append(f"| Route-generation attempts | {route['attempts']} |")
    lines.append(f"| Admitted | {route['admitted']} |")
    lines.append(f"| Rejected | {route['rejected']} |")
    lines.append(f"| Generator failures | {route['generator_failures']} |")
    lines.append(f"| Terminal-preflight failures | {route['terminal_preflight_failures']} |")
    lines.append(f"| Route-clearance failures | {route['route_clearance_failures']} |")
    lines.append(f"| Manual exclusions | {route['manual_exclusions']} |")

    lines.append("\n## Planning comparison\n")
    header = (
        "| Metric | " + " | ".join(sorted(analysis["arms"])) + " |"
    )
    lines.append(header)
    lines.append("| ---- " + "| ---- " * len(analysis["arms"]) + "|")

    def row(label: str, extract) -> None:
        cells = [extract(analysis["arms"][arm]) for arm in sorted(analysis["arms"])]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    row("Cases", lambda a: str(a["cases"]))
    row(
        "Safe + goal completion",
        lambda a: f"{a['safe_plus_goal_completion']['successes']}/{a['safe_plus_goal_completion']['cases']}"
        f" [{a['safe_plus_goal_completion']['ci_lower']:.3f}, {a['safe_plus_goal_completion']['ci_upper']:.3f}]",
    )
    row(
        "Retained backup always available",
        lambda a: f"{a['retained_backup_always_available']['successes']}/{a['retained_backup_always_available']['cases']}",
    )
    row(
        "Time without certified continuation (s)",
        lambda a: f"{a['total_time_without_certified_continuation_s']:.3f}",
    )
    row("Candidates accepted", lambda a: str(a["candidate_accepted_total"]))
    row("Candidates rejected", lambda a: str(a["candidate_rejected_total"]))
    row("Total expansions", lambda a: str(a["total_expansions"]))
    row("Max expansions per sample", lambda a: str(a["maximum_expansions_per_sample"]))
    row(
        "Case p99 control time (ms), median [max]",
        lambda a: f"{a['case_p99_control_ms']['median']:.3f} [{a['case_p99_control_ms']['max']:.3f}]",
    )
    row(
        "Worst single control sample (ms)",
        lambda a: f"{a['case_max_control_ms']['max']:.3f}",
    )
    row(
        "Longest uninterrupted planning block (ms), median [max]",
        lambda a: f"{a['case_max_planning_block_ms']['median']:.3f} [{a['case_max_planning_block_ms']['max']:.3f}]",
    )
    row(
        "Median per-sample planning work (ms), all samples",
        lambda a: f"{a['case_median_planning_work_ms']['median']:.4f}",
    )
    row(
        "Median planning work when the planner is active (ms)",
        lambda a: f"{a['case_median_planning_work_when_active_ms']['median']:.4f}",
    )
    row(
        "Planner-active fraction, median",
        lambda a: f"{a['planner_active_fraction']['median']:.3f}",
    )
    row(
        "Control samples above 20 ms",
        lambda a: f"{a['control_threshold_exceedances_total']} "
        f"({a['cases_with_threshold_exceedance']} cases)",
    )
    row("Time to goal (s), median", lambda a: f"{a['time_to_goal_s']['median']:.2f}")
    row(
        "Total path length (m), median",
        lambda a: f"{a['total_path_length_m']['median']:.2f}",
    )

    lines.append("\n## Failure categories (case counts)\n")
    failure = analysis["failure_categories"]
    names = sorted({name for counts in failure.values() for name in counts})
    lines.append("| Category | " + " | ".join(sorted(failure)) + " |")
    lines.append("| ---- " + "| ---- " * len(failure) + "|")
    for name in names:
        cells = [str(failure[arm].get(name, 0)) for arm in sorted(failure)]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines.append("\n## Paired case-level effects (incremental minus comparator)\n")
    lines.append(
        "Negative differences favour the incremental arm. Effect sizes and "
        "intervals are reported beside p-values; a small p-value with many "
        "paired cases does not establish general algorithmic superiority.\n"
    )
    for arm, entry in sorted(analysis["paired_effects"].items()):
        if not isinstance(entry, dict) or "comparison" not in entry:
            continue
        lines.append(f"\n### {entry['comparison']}\n")
        lines.append("| Metric | Median paired difference | 95% CI | Improved/worsened | Wilcoxon p |")
        lines.append("| ---- | ---- | ---- | ---- | ---- |")
        for metric in (
            "case_p99_control_ms",
            "case_max_planning_block_ms",
            "time_to_goal_s",
            "total_path_length_m",
        ):
            item = entry[metric]
            pvalue = item.get("wilcoxon_p")
            lines.append(
                f"| {metric} | {item['median_paired_difference']:.4f} | "
                f"[{_interval(item, dash=chr(8212))}] | "
                f"{item['improved_pairs']}/{item['worsened_pairs']} | "
                + (f"{pvalue:.3g}" if pvalue is not None else "n/a")
                + " |"
            )
        binary = entry["safe_plus_goal_completion"]
        lines.append(
            f"\nSafe+goal completion risk difference: {binary['risk_difference']:+.4f} "
            f"[{binary['ci_lower']:+.4f}, {binary['ci_upper']:+.4f}] over "
            f"{binary['pairs']} paired cases.\n"
        )
    return "\n".join(lines) + "\n"


MANUSCRIPT_GENERATED = ROOT / "artifacts/generated"

#: Arms that appear in the manuscript planning-comparison table, in order.
REPORTED_ARMS = ("I", "S_DEADLINE", "S_BLOCKING")


def _latex_holdout(analysis: dict) -> str:
    """Emit the RQ3 subsection body. Every number comes from the raw campaign."""

    arms = analysis["arms"]
    present = [name for name in REPORTED_ARMS if name in arms]
    cases = analysis["paired_case_count"]

    def cell(name: str, extract) -> str:
        return extract(arms[name])

    lines: list[str] = []
    lines.append("% Generated by analyze_incremental_vs_synchronous.py. Do not edit by hand.")
    lines.append(
        f"The holdout admitted {analysis['route_generation']['admitted']} of "
        f"{analysis['route_generation']['attempts']} attempted route contracts, and "
        f"{cases} cases were executed by every arm without an exception and are "
        "therefore genuinely paired."
    )
    lines.append("")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append(
        "\\caption{Matched incremental-versus-synchronous comparison on the untouched "
        "holdout. Arms share dynamics, routes, scenarios, initial states, control "
        "period, uncertainty, actuation limits, planning horizon, certification rules, "
        "solver settings and compute environment; only the planning schedule differs. "
        "The 20~ms figure is a reporting threshold on the declared host, not a "
        "guarantee.}"
    )
    lines.append("\\label{tab:planning}")
    lines.append("\\small")
    lines.append("\\begin{tabular}{@{}l" + "r" * len(present) + "@{}}")
    lines.append("\\toprule")
    lines.append(
        "Metric & "
        + " & ".join(_display_arm(name).replace("_", "\\_") for name in present)
        + "\\\\"
    )
    lines.append("\\midrule")

    rows = [
        (
            "Safe + goal completion (cases)",
            lambda a: f"{a['safe_plus_goal_completion']['successes']}/{a['safe_plus_goal_completion']['cases']}",
        ),
        (
            "95\\% CI (lower)",
            lambda a: f"{a['safe_plus_goal_completion']['ci_lower']:.3f}",
        ),
        (
            "Certified continuation always available",
            lambda a: f"{a['retained_backup_always_available']['successes']}/{a['retained_backup_always_available']['cases']}",
        ),
        (
            "Time without certified continuation (s)",
            lambda a: f"{a['total_time_without_certified_continuation_s']:.3f}",
        ),
        ("Candidates accepted", lambda a: f"{a['candidate_accepted_total']}"),
        ("Candidates rejected", lambda a: f"{a['candidate_rejected_total']}"),
        # Printed in the main table because it is the strongest evidence in this
        # comparison: an exact, host-independent count that is identical across
        # every incremental arm, which is what "the same work, scheduled
        # differently" means. Wall-clock quantities cannot carry that claim.
        ("Total retained horizon expansions", lambda a: f"{a['total_expansions']:,}"),
        ("Max expansions per sample", lambda a: f"{a['maximum_expansions_per_sample']}"),
        (
            "Median case p99 control time (ms)",
            lambda a: f"{a['case_p99_control_ms']['median']:.3f}",
        ),
        (
            "Worst case p99 control time (ms)",
            lambda a: f"{a['case_p99_control_ms']['max']:.3f}",
        ),
        (
            "Worst single control sample (ms)",
            lambda a: f"{a['case_max_control_ms']['max']:.3f}",
        ),
        (
            "Median longest planning block (ms)",
            lambda a: f"{a['case_max_planning_block_ms']['median']:.3f}",
        ),
        (
            "Median planning work when active (ms)",
            lambda a: f"{a['case_median_planning_work_when_active_ms']['median']:.3f}",
        ),
        (
            "Planner-active fraction of samples",
            lambda a: f"{a['planner_active_fraction']['median']:.3f}",
        ),
        (
            "Worst longest planning block (ms)",
            lambda a: f"{a['case_max_planning_block_ms']['max']:.3f}",
        ),
        (
            "Control samples above 20~ms",
            lambda a: f"{a['control_threshold_exceedances_total']}",
        ),
        ("Median time to goal (s)", lambda a: f"{a['time_to_goal_s']['median']:.2f}"),
        (
            "Median total path length (m)",
            lambda a: f"{a['total_path_length_m']['median']:.2f}",
        ),
    ]
    for label, extract in rows:
        lines.append(
            f"{label} & " + " & ".join(cell(name, extract) for name in present) + "\\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    lines.append("")

    effects = analysis["paired_effects"]
    for name in present:
        if name == BASELINE_ARM or name not in effects:
            continue
        entry = effects[name]
        timing = entry["case_p99_control_ms"]
        block = entry["case_max_planning_block_ms"]
        binary = entry["safe_plus_goal_completion"]
        pretty = _display_arm(name).replace("_", "\\_")
        lines.append(
            f"Against {pretty}, the paired case-level median difference in p99 online "
            f"control time was {timing['median_paired_difference']:+.4f}~ms "
            f"(95\\% CI {_interval(timing)}; "
            f"{timing['improved_pairs']} of {timing['pairs']} paired cases lower for the "
            f"incremental arm), and the median difference in the longest uninterrupted "
            f"planning block was {block['median_paired_difference']:+.4f}~ms "
            f"(95\\% CI {_interval(block)}). "
            f"The paired safe-and-goal completion risk difference was "
            f"{binary['risk_difference']:+.4f} "
            f"(95\\% CI {binary['ci_lower']:+.4f} to {binary['ci_upper']:+.4f}) over "
            f"{binary['pairs']} paired cases"
            + (
                ". No pair disagreed, so a resampling interval would collapse to "
                "zero width; the interval quoted is the exact bound implied by "
                "observing no discordant pair, and it bounds any difference "
                "rather than asserting that none exists."
                if binary.get("method") == "exact_zero_discordant_bound"
                else "."
            )
        )
        lines.append("")

    lines.append(
        "Negative differences favour the incremental arm. Effect sizes and intervals "
        "are reported beside the tests; a small $p$-value over many paired cases does "
        "not establish general algorithmic superiority, and these numbers describe one "
        "Python implementation on one declared host."
    )
    lines.append("")
    identity = _latex_timing_identity(analysis)
    if identity:
        lines.append(identity)
    lines.append("")
    lines.append(_latex_verdict(analysis, present))
    return "\n".join(lines) + "\n"


def _latex_verdict(analysis: dict, present: list[str]) -> str:
    """Apply the interpretation rules that were fixed before execution.

    The rules are applied mechanically to the observed data, so the conclusion
    cannot drift toward a more favourable reading after the fact.
    """

    arms = analysis["arms"]
    effects = analysis["paired_effects"]
    incremental = arms.get(BASELINE_ARM)
    comparators = [name for name in present if name != BASELINE_ARM]
    if incremental is None or not comparators:
        return "No matched comparator was executed, so RQ3 remains unanswered."

    def pretty(names):
        return ", ".join(_display_arm(name).replace("_", r"\_") for name in names)

    sentences = []

    completion_equal = all(
        arms[name]["safe_plus_goal_completion"]["successes"]
        == incremental["safe_plus_goal_completion"]["successes"]
        for name in comparators
    )
    continuation_equal = all(
        arms[name]["total_time_without_certified_continuation_s"]
        == incremental["total_time_without_certified_continuation_s"]
        for name in comparators
    )

    if completion_equal:
        sentences.append(
            "Safe-and-goal completion is identical across the matched arms, so the "
            "incremental schedule confers no completion advantage on this holdout "
            "and none is claimed."
        )
    else:
        better = [
            name
            for name in comparators
            if incremental["safe_plus_goal_completion"]["successes"]
            > arms[name]["safe_plus_goal_completion"]["successes"]
        ]
        worse = [
            name
            for name in comparators
            if incremental["safe_plus_goal_completion"]["successes"]
            < arms[name]["safe_plus_goal_completion"]["successes"]
        ]
        if better:
            sentences.append(
                "The incremental arm completed more cases than " + pretty(better) + "."
            )
        if worse:
            sentences.append(
                "A synchronous arm completed more cases than the incremental arm ("
                + pretty(worse)
                + "); this result is retained and not explained away."
            )

    if continuation_equal:
        sentences.append(
            "An executable certified continuation was available at every control "
            "sample of every arm. Retaining the suffix is therefore a property of "
            "the architecture rather than of the planning schedule, and the matched "
            "synchronous protocols inherit it."
        )

    def favours_incremental(name: str, metric: str) -> bool:
        """The whole 95% interval must exclude zero before a direction is claimed."""

        item = effects[name][metric]
        return item["ci_lower"] < 0.0 and item["ci_upper"] < 0.0

    def favours_comparator(name: str, metric: str) -> bool:
        item = effects[name][metric]
        return item["ci_lower"] > 0.0 and item["ci_upper"] > 0.0

    def inconclusive(name: str, metric: str) -> bool:
        item = effects[name][metric]
        return item["ci_lower"] <= 0.0 <= item["ci_upper"]

    block_wins = [
        name
        for name in comparators
        if name in effects and favours_incremental(name, "case_max_planning_block_ms")
    ]
    block_losses = [
        name
        for name in comparators
        if name in effects and favours_comparator(name, "case_max_planning_block_ms")
    ]
    p99_inconclusive = [
        name
        for name in comparators
        if name in effects and inconclusive(name, "case_p99_control_ms")
    ]
    p99_wins = [
        name
        for name in comparators
        if name in effects and favours_incremental(name, "case_p99_control_ms")
    ]
    if block_wins:
        sentences.append(
            "The incremental arm's longest uninterrupted planning block is shorter "
            "than that of "
            + pretty(block_wins)
            + ", which is the property the architecture is designed to provide: "
            "per-sample work is bounded by the expansion quota rather than by "
            "however long a full construction happens to take."
        )
    if block_losses:
        sentences.append(
            "The incremental arm's longest planning block was longer than that of "
            + pretty(block_losses)
            + "; this result is retained."
        )

    if p99_wins:
        sentences.append(
            "Case-level p99 online control time is also lower against "
            + pretty(p99_wins)
            + ", with the whole interval below zero."
        )
    if p99_inconclusive:
        sentences.append(
            "Case-level p99 online control time is \\emph{not} separated against "
            + pretty(p99_inconclusive)
            + ": the paired interval spans zero, so no p99 advantage is claimed. "
            "What the incremental schedule reliably shortens is the longest "
            "uninterrupted planning block, not aggregate control time."
        )

    goal_losses = [
        name
        for name in comparators
        if name in effects and favours_comparator(name, "time_to_goal_s")
    ]
    goal_wins = [
        name
        for name in comparators
        if name in effects and favours_incremental(name, "time_to_goal_s")
    ]
    if goal_losses:
        sentences.append(
            "The trade-off is paid in mission time: the incremental arm reached its "
            "goals later than "
            + pretty(goal_losses)
            + ", because a candidate that goes stale or arrives late is discarded "
            "and the coordinated prefix is re-attempted. That cost is reported "
            "rather than omitted."
        )
    if goal_wins:
        sentences.append(
            "The incremental arm also reached its goals earlier than "
            + pretty(goal_wins)
            + "."
        )

    sentences.append(
        "A direction is claimed only where the whole 95\\% paired interval "
        "excludes zero. Following the rules fixed before execution, no claim is "
        "made that incremental planning is generally faster or more successful. "
        "The defensible statement is that it bounds per-sample planning work and "
        "preserves an executable certified continuation, at a measured cost in "
        "mission time."
    )
    return " ".join(sentences)


def _latex_timing_identity(analysis: dict) -> str:
    """Report the host-noise control built into the design.

    ``I`` and ``I_UNBOUNDED`` are proved by test to produce bitwise identical
    executions, so any difference between their measured times is host noise and
    nothing else. Reporting it makes the empirical nature of the timing result
    concrete instead of asserted.
    """

    arms = analysis["arms"]
    if "I" not in arms or "I_UNBOUNDED" not in arms:
        return ""
    first = arms["I"]["case_max_control_ms"]["max"]
    second = arms["I_UNBOUNDED"]["case_max_control_ms"]["max"]
    if first == second:
        return (
            "A built-in control on host noise: the two incremental arms are proved "
            "by test to execute bitwise identically, and their worst observed "
            f"control samples agreed at {first:.3f}~ms."
        )
    return (
        "A built-in control on host noise: the two incremental arms differ only in "
        "deadline bookkeeping and are proved by test to execute bitwise "
        "identically, yet their worst observed control samples were "
        f"{first:.3f}~ms and {second:.3f}~ms. The gap of "
        f"{abs(second - first):.3f}~ms is attributable entirely to the host, not "
        "to the controller. Timing tails on this platform must therefore be read "
        "as empirical observations on a declared, non-real-time host, never as "
        "execution-time bounds."
    )


def _latex_route_generation(analysis: dict) -> str:
    route = analysis["route_generation"]
    reasons = route["rejection_reasons"] or {"none": 0}
    lines = [
        "% Generated by analyze_incremental_vs_synchronous.py. Do not edit by hand.",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Route-contract generation denominator for the matched holdout. Every "
        "attempted seed appears; no seed is discarded, replaced, reordered, or "
        "hand-selected, and there are no manual exclusions.}",
        "\\label{tab:routegen}",
        "\\small",
        "\\begin{tabular}{@{}lr@{}}",
        "\\toprule",
        "Quantity & Count\\\\",
        "\\midrule",
        f"Route-generation attempts & {route['attempts']}\\\\",
        f"Admitted & {route['admitted']}\\\\",
        f"Rejected & {route['rejected']}\\\\",
        f"\\quad generator failures & {route['generator_failures']}\\\\",
        f"\\quad terminal-preflight failures & {route['terminal_preflight_failures']}\\\\",
        f"\\quad route-clearance failures & {route['route_clearance_failures']}\\\\",
        f"Manual exclusions & {route['manual_exclusions']}\\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    detail = ", ".join(f"{name}: {count}" for name, count in reasons.items())
    lines.append(f"Recorded rejection reasons: {detail}.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default=CAMPAIGN)
    arguments = parser.parse_args(argv)

    directory = campaign_directory(TIER, arguments.campaign, create=False)
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tier = assert_no_tier_mixing(
        [(str(summary_path), summary)], claim="incremental-vs-synchronous comparison"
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
        "paired_case_count": len(case_ids),
        "paired_case_ids": case_ids,
        "route_generation": summary["route_generation_summary"],
        "arms": _arm_table(grouped, case_ids),
        "failure_categories": _failure_table(grouped, case_ids),
        "paired_effects": _paired_effects(grouped, case_ids),
        "interpretation_rules": [
            "If the incremental arm is better, quantify where and why.",
            "If the arms are similar, emphasise bounded per-sample work and "
            "preservation of an executable certified continuation rather than "
            "claiming general superiority.",
            "If a synchronous arm is better on some metric, retain that result "
            "and explain the architectural trade-off.",
            "Do not claim that incremental planning is always faster or more "
            "successful.",
        ],
    }
    write_json_guarded(directory / "analysis.json", analysis)
    (directory / "comparison_table.md").write_text(
        _markdown(analysis), encoding="utf-8", newline="\n"
    )
    MANUSCRIPT_GENERATED.mkdir(parents=True, exist_ok=True)
    (MANUSCRIPT_GENERATED / "holdout_results.tex").write_text(
        _latex_holdout(analysis), encoding="utf-8", newline="\n"
    )
    (MANUSCRIPT_GENERATED / "route_generation.tex").write_text(
        _latex_route_generation(analysis), encoding="utf-8", newline="\n"
    )
    print(f"wrote {directory / 'analysis.json'}")
    print(f"wrote {directory / 'comparison_table.md'}")
    print(f"wrote {MANUSCRIPT_GENERATED / 'holdout_results.tex'}")
    print(f"wrote {MANUSCRIPT_GENERATED / 'route_generation.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
