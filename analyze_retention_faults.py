"""Analysis of the retention fault-injection experiment (roadmap R-12).

Reports whether carrying a certified suffix across a replanning point preserves
the ability to act, separating two causes of loss that must not be conflated:

* **injected** -- the fault schedule made the attempt skipped, late or
  infeasible;
* **intrinsic** -- no fault was injected, but replanning from the current state
  was genuinely infeasible.

The second was not anticipated. The pre-registered control condition stated that
the two arms must be indistinguishable at a zero fault rate; they are not, and
the analysis reports that failure explicitly rather than reinterpreting it.

Usage
-----
    python analyze_retention_faults.py
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
from ma_revision.statistics import case_proportion, describe  # noqa: E402

TIER = "ablations"
CAMPAIGN = "retention_faults_v1"
RETAINED = "retained"
SOLVE_DEPENDENT = "solve_dependent"
MANUSCRIPT_GENERATED = ROOT / "artifacts/generated"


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


def _loss_cause(row: dict) -> str | None:
    """Why a run lost its certified command, if it did."""

    if row.get("lost_command_step") is None:
        return None
    injected = int(row.get("schedule", {}).get("faults", 0))
    return "injected_fault" if injected > 0 else "intrinsic_infeasibility"


def _cell(rows: list[dict]) -> dict:
    executed = [row for row in rows if row.get("plan_valid")]
    completed = [row for row in executed if row.get("outcome") == "completed"]
    causes = Counter(
        cause for cause in (_loss_cause(row) for row in executed) if cause
    )
    return {
        "executed": len(executed),
        "completed": len(completed),
        "completion": case_proportion(
            [row.get("outcome") == "completed" for row in executed]
        ).as_dict(),
        "loss_causes": dict(sorted(causes.items())),
        # How many replacements actually installed. If this is zero while the
        # arm still completes, the mission never needed a replacement and the
        # result is about preserving a sufficient plan, not about enabling
        # progress that depends on a new one.
        "replans_succeeded": int(sum(row.get("replans_succeeded", 0)
                                     for row in executed)),
        "cases_needing_a_replacement": int(sum(
            1 for row in executed if row.get("replans_succeeded", 0) > 0
        )),
        "faults_absorbed": describe(
            sorted(float(row.get("faults_absorbed", 0)) for row in executed)
        ),
        "certified_command_fraction": describe(
            sorted(float(row["certified_command_fraction"]) for row in executed
                   if row.get("certified_command_fraction") is not None)
        ),
        "terminal_continuation_samples": describe(
            sorted(float(row.get("terminal_continuation_samples", 0))
                   for row in executed)
        ),
    }


def analyse(summary: dict) -> dict:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in summary["rows"]:
        grouped[(float(row.get("fault_rate", 0.0)), row.get("arm"))].append(row)

    rates = sorted({rate for rate, _ in grouped})
    table = {
        f"{rate:g}": {arm: _cell(grouped[(rate, arm)]) for arm in (RETAINED, SOLVE_DEPENDENT)}
        for rate in rates
    }

    zero = table.get("0", {})
    control_holds = bool(
        zero
        and zero[RETAINED]["completed"] == zero[RETAINED]["executed"]
        and zero[SOLVE_DEPENDENT]["completed"] == zero[SOLVE_DEPENDENT]["executed"]
    )

    intrinsic_cases = sorted({
        row["case_id"] for row in summary["rows"]
        if row.get("plan_valid") and _loss_cause(row) == "intrinsic_infeasibility"
    })
    intrinsic_families = sorted({
        row["family"] for row in summary["rows"]
        if row.get("plan_valid") and _loss_cause(row) == "intrinsic_infeasibility"
    })

    # Paired over identical (case, rate): the schedule is replayed in both arms.
    #
    # The pairing is exact, but the *rows* are not independent: each base
    # scenario contributes one row per fault rate, so 16 scenarios produce 64
    # rows. Treating those 64 as 64 independent observations is what made the
    # previously reported interval too narrow. Two honest reports replace it: a
    # cluster bootstrap whose unit is the base scenario, and the per-rate
    # effects, each of which is a genuinely independent set of 16 pairs.
    paired_retained, paired_solve, paired_clusters = [], [], []
    per_rate: dict[float, tuple[list[bool], list[bool]]] = defaultdict(
        lambda: ([], [])
    )
    by_key: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for row in summary["rows"]:
        if row.get("plan_valid"):
            by_key[(row["case_id"], float(row["fault_rate"]))][row["arm"]] = row
    for (case_id, rate), pair in sorted(by_key.items()):
        if RETAINED in pair and SOLVE_DEPENDENT in pair:
            retained_completed = pair[RETAINED]["outcome"] == "completed"
            solve_completed = pair[SOLVE_DEPENDENT]["outcome"] == "completed"
            paired_retained.append(retained_completed)
            paired_solve.append(solve_completed)
            paired_clusters.append(case_id)
            per_rate[rate][0].append(retained_completed)
            per_rate[rate][1].append(solve_completed)

    from ma_revision.statistics import (
        clustered_paired_risk_difference,
        paired_risk_difference,
    )

    rate_effects = {
        f"{rate:g}": paired_risk_difference(retained, solve)
        for rate, (retained, solve) in sorted(per_rate.items())
    }

    return {
        "experimental_unit": (
            "The base scenario is the independent unit. Each of the "
            f"{len(set(paired_clusters))} scenarios contributes one paired row "
            f"per unavailability rate, giving {len(paired_retained)} paired rows that are "
            "clustered rather than independent. The pooled interval is a cluster "
            "bootstrap over scenarios; the per-rate intervals each use one row "
            "per scenario and need no clustering."
        ),
        "clustered_completion_difference": clustered_paired_risk_difference(
            paired_retained, paired_solve, paired_clusters
        ),
        "completion_difference_by_rate": rate_effects,
        "table": table,
        "fault_rates": rates,
        "control_condition_holds": control_holds,
        "control_note": (
            "The pre-registered control required both arms to complete every "
            "case at a zero unavailability rate. It did not hold: the solve-dependent "
            "arm lost its certified command in "
            f"{zero.get(SOLVE_DEPENDENT, {}).get('executed', 0) - zero.get(SOLVE_DEPENDENT, {}).get('completed', 0)} "
            "cases with no injected fault. The cause is intrinsic replanning "
            "infeasibility, not the injection mechanism, and it is reported "
            "rather than reinterpreted."
        ),
        "intrinsic_infeasibility": {
            "cases": intrinsic_cases,
            "families": intrinsic_families,
            "meaning": (
                "Replanning from the state reached at the first replanning point "
                "was genuinely infeasible, with nothing injected. An "
                "architecture that discards its suffix therefore loses the "
                "ability to act even when nothing goes wrong with the planner."
            ),
        },
        "unclustered_completion_difference": dict(
            paired_risk_difference(paired_retained, paired_solve),
            caution=(
                "Retained for comparison only. This interval assumes the 64 "
                "rows are independent; they are not, and it is therefore too "
                "narrow. It is not reported in the manuscript."
            ),
        ),
        "pooling_policy": (
            "Every pair shares a case, an unavailability rate and a replayed schedule, so "
            "the comparison is genuinely paired. Rows sharing a base scenario "
            "are clustered, and the pooled interval accounts for that."
        ),
    }


def _latex(analysis: dict) -> str:
    table = analysis["table"]
    lines = [
        "% Generated by analyze_retention_faults.py. Do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Retention under fresh-plan unavailability. Two arms differ "
        r"in exactly one property: whether a certified suffix is carried across "
        r"a replanning point. Both run identical scenarios under an identical, "
        r"replayed unavailability schedule. ``Lost'' counts runs in which no "
        r"certified command existed and the run was stopped; it is a loss of "
        r"the ability to continue under assurance, not a collision. The "
        r"recorded artefacts use the earlier identifier \texttt{fault} for this "
        r"event; the two names denote the same injected condition.}",
        r"\label{tab:retention}",
        r"\small",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Injected unavailability rate & \multicolumn{2}{c}{Completed} & "
        r"\multicolumn{2}{c}{Unavailable attempts absorbed}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r" & retained & solve-dependent & retained & solve-dependent\\",
        r"\midrule",
    ]
    for name in sorted(table, key=float):
        cell = table[name]
        r, s = cell[RETAINED], cell[SOLVE_DEPENDENT]
        lines.append(
            f"${float(name):.2f}$ & {r['completed']}/{r['executed']} & "
            f"{s['completed']}/{s['executed']} & "
            f"{r['faults_absorbed'].get('median', 0):.1f} & "
            f"{s['faults_absorbed'].get('median', 0):.1f}" + r"\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "", _verdict(analysis)]
    return "\n".join(lines) + "\n"


def _verdict(analysis: dict) -> str:
    table = analysis["table"]
    effect = analysis["clustered_completion_difference"]
    sentences: list[str] = []

    top = max(table, key=float)
    r, s = table[top][RETAINED], table[top][SOLVE_DEPENDENT]
    sentences.append(
        f"At the highest injected unavailability rate the retained arm completed "
        f"{r['completed']} of {r['executed']} cases while the solve-dependent "
        f"arm completed {s['completed']} of {s['executed']}, absorbing a median "
        f"of {r['faults_absorbed'].get('median', 0):.0f} unavailable planning "
        f"attempts without ever losing a certified command, and installing "
        f"{r['replans_succeeded']} replacements."
    )
    sentences.append(
        "The experimental unit is the base scenario, not the row. Each of the "
        f"{effect['clusters']} scenarios contributes one paired row per "
        f"unavailability rate, so the {effect['rows']} paired rows are clustered rather than "
        "independent, and the pooled interval below is a cluster bootstrap that "
        f"resamples whole scenarios --- {effect['clusters']} of them, which is "
        "few enough that the pooled interval should be read as a summary of the "
        "designed ladder rather than as a population estimate: pooled "
        "completion risk difference "
        f"{effect['risk_difference']:+.2f} (95\\% CI "
        f"{effect['ci_lower']:+.2f} to {effect['ci_upper']:+.2f}, "
        f"{effect['discordant_clusters']} of {effect['clusters']} scenarios "
        "discordant)."
    )
    by_rate = analysis["completion_difference_by_rate"]
    described = "; ".join(
        f"rate {float(name):.2f}: {item['risk_difference']:+.2f} "
        f"({item['ci_lower']:+.2f} to {item['ci_upper']:+.2f}, "
        f"{item['discordant_pairs']}/{item['pairs']} discordant)"
        if item.get("method") != "exact_zero_discordant_bound"
        else f"rate {float(name):.2f}: {item['risk_difference']:+.2f} "
             f"(no discordant pair; $|\\Delta| < {item['ci_upper']:.2f}$)"
        for name, item in sorted(by_rate.items(), key=lambda kv: float(kv[0]))
    )
    sentences.append(
        "Because each unavailability rate uses one row per scenario, the per-rate "
        "effects need no clustering and are reported directly --- " + described +
        " --- and they are the primary result; the pooled figure is a summary "
        "across a designed rate ladder, not a sample from a population of rates."
    )

    if not analysis["control_condition_holds"]:
        families = ", ".join(analysis["intrinsic_infeasibility"]["families"])
        sentences.append(
            "One pre-registered expectation was not met, and it is reported "
            "rather than reinterpreted. The zero-unavailability row was declared a "
            "control in which both arms should be indistinguishable. They were "
            "not: with nothing injected at all, the solve-dependent arm still "
            f"lost its certified command in the {families} family, because "
            "replanning from the state reached at the first replanning point "
            "was itself infeasible. That was not anticipated."
        )
        sentences.append(
            "Two consequences follow and only one of them is favourable. The "
            "loss is consistent with a broader role for retention than the "
            "experiment set out to test, since an architecture that discards "
            "its suffix can lose the ability to act even when the planner "
            "behaves perfectly. But the intended interpretation of the "
            "zero-unavailability row is invalidated: it measures intrinsic replanning "
            "infeasibility, not a null difference, so it cannot serve as the "
            "control it was declared to be, and it is reported separately for "
            "that reason rather than folded into the effect."
        )

    return " ".join(sentences)


def _markdown(analysis: dict) -> str:
    lines = ["# Retention fault injection\n",
             f"> {analysis['pooling_policy']}\n",
             f"> Control condition holds: {analysis['control_condition_holds']}\n",
             f"> {analysis['control_note']}\n",
             "\n| Rate | Arm | Completed | Executed | Loss causes | Faults absorbed (median) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name in sorted(analysis["table"], key=float):
        for arm in (RETAINED, SOLVE_DEPENDENT):
            c = analysis["table"][name][arm]
            lines.append(
                f"| {name} | {arm} | {c['completed']} | {c['executed']} | "
                f"{c['loss_causes'] or '-'} | {c['faults_absorbed'].get('median', 0)} |"
            )
    lines.append("\n## Intrinsic infeasibility\n")
    lines.append(f"```\n{json.dumps(analysis['intrinsic_infeasibility'], indent=2)}\n```")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)

    directory = campaign_directory(TIER, CAMPAIGN, create=False)
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tier = assert_no_tier_mixing(
        [(str(summary_path), summary)], claim="retention fault injection"
    )

    analysis = analyse(summary)
    analysis.update(
        tier=tier,
        source_summary_sha256=sha256_file(summary_path),
        provenance=summary["provenance"],
    )
    write_json_guarded(directory / "analysis.json", analysis)
    (directory / "retention_report.md").write_text(
        _markdown(analysis), encoding="utf-8", newline="\n"
    )
    MANUSCRIPT_GENERATED.mkdir(parents=True, exist_ok=True)
    (MANUSCRIPT_GENERATED / "retention.tex").write_text(
        _latex(analysis), encoding="utf-8", newline="\n"
    )
    print(f"wrote {directory / 'analysis.json'}")
    print(f"wrote {MANUSCRIPT_GENERATED / 'retention.tex'}")
    print(_verdict(analysis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
