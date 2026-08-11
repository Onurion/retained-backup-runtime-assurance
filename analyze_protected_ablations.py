"""Targeted-ablation table, generated from the frozen protected campaign.

This table was the last one in the manuscript written out by hand, and being
written out by hand is why it kept three intervals of the form ``0.0 (0.0,
0.0)`` after the generating statistics had already been corrected. A degenerate
bootstrap interval is an artefact of resampling a sample in which every pair
agrees; it is not a statement that the effect is known to be exactly zero, and
printing it claims a precision no experiment can supply.

The protected campaign is read only. Nothing here writes to it, and the pairing
is reconstructed from its recorded rows rather than from the summary marginals,
because the number of discordant pairs -- the quantity that decides whether an
interval is degenerate -- cannot be recovered from marginals alone.

Usage
-----
    python analyze_protected_ablations.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ma_revision.statistics import paired_risk_difference  # noqa: E402

PROTECTED_SUMMARY = ROOT / "results/ma_isrl/wp2/manuscript_protected_v3/summary.json"
PROTECTED_ANALYSIS = (
    ROOT
    / "results/ma_isrl/wp2/manuscript_protected_v3/manuscript_package"
    / "manuscript_analysis.json"
)
MANUSCRIPT_GENERATED = ROOT / "artifacts/generated"
#: Under a campaign directory like every other artefact, rather than loose at
#: the tier root, so the provenance convention holds without exceptions.
REPORT = ROOT / "experiments/protected_analysis/ablations_report.md"

#: Largest tolerated disagreement between the frozen point estimate and the one
#: recomputed here, in risk-difference units. The two should agree exactly; the
#: tolerance exists to make an accidental change in pairing fail loudly rather
#: than pass by rounding.
POINT_ESTIMATE_TOLERANCE = 1e-9

PROPOSED = "P"
GOAL_METRIC = "all_goals_reached_5cm"

#: Ablation condition -> printed label. Order is the printed order.
ABLATIONS = (
    ("A_RESET", "No reset"),
    ("A_ROUTE", "Legacy route"),
    ("A_SYNC", "Synchronous (invalid)"),
    ("A_Q8", "Quota 8"),
    ("A_Q32", "Quota 32"),
    ("A_U05", "0.5 uncertainty"),
    ("A_U15", "1.5 uncertainty"),
)


def _goal_reached(row: dict) -> bool:
    return bool(row.get("metrics", {}).get(GOAL_METRIC))


def _deadlocked(row: dict) -> bool:
    return bool(row.get("metrics", {}).get("deadlock_detected"))


def analyse(summary: dict, frozen: dict) -> dict:
    """Reproduce the frozen ablation effects and repair only invalid intervals.

    The frozen campaign is authoritative for every number it reports validly.
    Recomputing the interval here with a different bootstrap stream would move
    published bounds for no scientific reason, so the recomputation is used for
    two things only: to check that the pairing still yields the recorded point
    estimate, and to supply an honest interval where the recorded one is
    degenerate.
    """

    rows = summary["rows"]
    proposed = {row["case_id"]: row for row in rows if row["condition"] == PROPOSED}
    recorded = {item["ablation"]: item for item in frozen["ablations"]}

    entries = []
    for condition, label in ABLATIONS:
        ablation_rows = [row for row in rows if row["condition"] == condition]
        exceptions = [row for row in ablation_rows if row.get("exception")]
        executed = [row for row in ablation_rows if not row.get("exception")]

        entry = {
            "condition": condition,
            "label": label,
            "rows": len(ablation_rows),
            "exceptions": len(exceptions),
            "goal_complete": sum(1 for row in executed if _goal_reached(row)),
            "deadlocks": sum(1 for row in executed if _deadlocked(row)),
            "executed": len(executed),
        }

        if not executed:
            # Every row was rejected before simulation. There is no comparison
            # to make and reporting one would invent an effect from nothing.
            entry["valid_comparison"] = False
            entry["invalid_reason_counts"] = _reason_counts(exceptions)
            entries.append(entry)
            continue

        paired_cases = [row["case_id"] for row in executed if row["case_id"] in proposed]
        treatment = [_goal_reached(proposed[case]) for case in paired_cases]
        control = [_goal_reached(row) for row in executed
                   if row["case_id"] in proposed]
        effect = paired_risk_difference(treatment, control)
        entry["valid_comparison"] = True
        entry["paired_cases"] = len(paired_cases)
        entry["recomputed_effect"] = effect

        frozen_entry = recorded[condition]
        frozen_point = float(frozen_entry["paired_goal_risk_difference"])
        if abs(frozen_point - effect["risk_difference"]) > POINT_ESTIMATE_TOLERANCE:
            raise ValueError(
                f"{condition}: recomputed risk difference "
                f"{effect['risk_difference']!r} does not reproduce the frozen "
                f"{frozen_point!r}; the pairing has changed and the table must "
                "not be regenerated until that is explained"
            )
        frozen_low, frozen_high = (float(value) for value in
                                   frozen_entry["bootstrap_95_ci"])
        entry["risk_difference"] = frozen_point
        if frozen_low == frozen_high:
            # The recorded interval is degenerate. It is replaced, not because
            # the frozen campaign is wrong, but because a percentile bootstrap
            # cannot express what a sample with no discordant pair supports.
            if effect["method"] != "exact_zero_discordant_bound":
                raise ValueError(
                    f"{condition}: the frozen interval is degenerate but the "
                    "recomputed sample has discordant pairs; these cannot both "
                    "be true"
                )
            entry["interval_source"] = "exact_zero_discordant_bound"
            entry["ci_lower"] = effect["ci_lower"]
            entry["ci_upper"] = effect["ci_upper"]
            entry["discordant_pairs"] = 0
        else:
            entry["interval_source"] = "frozen_protected_bootstrap"
            entry["ci_lower"] = frozen_low
            entry["ci_upper"] = frozen_high
            entry["discordant_pairs"] = effect["discordant_pairs"]
        entries.append(entry)

    return {
        "source_summary": str(PROTECTED_SUMMARY.relative_to(ROOT)).replace("\\", "/"),
        "protocol": summary.get("protocol"),
        "proposed_condition": PROPOSED,
        "goal_metric": GOAL_METRIC,
        "ablations": entries,
        "interval_policy": (
            "Intervals are the frozen campaign's, except where the frozen "
            "interval has zero width. A percentile bootstrap over a sample with "
            "no discordant pair returns [0, 0], which claims a precision no "
            "experiment supplies; those three are replaced by the exact bound "
            "implied by observing no discordant pair in n trials, "
            "1 - alpha**(1/n). No other recorded number is changed, and the "
            "point estimates are checked against the frozen values."
        ),
    }


def _reason_counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        key = str(row.get("exception"))
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _effect_cell(entry: dict) -> str:
    if not entry["valid_comparison"]:
        return r"Not estimable; see Sec.~\ref{sec:results-rq3}"
    point = 100.0 * entry["risk_difference"]
    if entry["interval_source"] == "exact_zero_discordant_bound":
        bound = 100.0 * entry["ci_upper"]
        return f"{point:.1f}; no discordant pair, $|\\Delta| < {bound:.1f}$ pp"
    low = 100.0 * entry["ci_lower"]
    high = 100.0 * entry["ci_upper"]
    return f"{point:.1f} ({low:.1f}, {high:.1f}) pp"


def _latex(analysis: dict) -> str:
    lines = [
        "% Generated by analyze_protected_ablations.py. Do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Targeted ablations. Effects are matched proposed-minus-ablation "
        r"goal-completion differences over the cases both arms executed. Where "
        r"no pair is discordant the percentile bootstrap is degenerate and the "
        r"exact one-sided bound is reported instead: an interval of zero width "
        r"would claim a precision the data cannot supply.}",
        r"\label{tab:ablations}",
        r"\small",
        r"\begin{tabular}{@{}lrrrrl@{}}",
        r"\toprule",
        r"Ablation & Rows & Exceptions & Goals & Deadlocks & Effect (95\% CI)\\",
        r"\midrule",
    ]
    for entry in analysis["ablations"]:
        goals = (
            f"{entry['goal_complete']}/{entry['executed']}"
            if entry["executed"] else "--"
        )
        deadlocks = str(entry["deadlocks"]) if entry["executed"] else "--"
        lines.append(
            f"{entry['label']} & {entry['rows']} & {entry['exceptions']} & "
            f"{goals} & {deadlocks} & {_effect_cell(entry)}" + r"\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines) + "\n"


def _markdown(analysis: dict) -> str:
    lines = [
        "# Targeted ablations (frozen protected campaign)\n",
        f"> Source: `{analysis['source_summary']}` (read only)\n",
        f"> {analysis['interval_policy']}\n",
        "\n| Ablation | Rows | Exceptions | Goals | Deadlocks | Effect |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for entry in analysis["ablations"]:
        goals = (
            f"{entry['goal_complete']}/{entry['executed']}"
            if entry["executed"] else "-"
        )
        lines.append(
            f"| {entry['label']} | {entry['rows']} | {entry['exceptions']} | "
            f"{goals} | {entry['deadlocks'] if entry['executed'] else '-'} | "
            f"{_effect_cell(entry)} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)

    summary = json.loads(PROTECTED_SUMMARY.read_text(encoding="utf-8"))
    frozen = json.loads(PROTECTED_ANALYSIS.read_text(encoding="utf-8"))
    analysis = analyse(summary, frozen)

    MANUSCRIPT_GENERATED.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    (MANUSCRIPT_GENERATED / "ablations.tex").write_text(
        _latex(analysis), encoding="utf-8", newline="\n"
    )
    REPORT.write_text(_markdown(analysis), encoding="utf-8", newline="\n")
    print(f"wrote {MANUSCRIPT_GENERATED / 'ablations.tex'}")
    print(f"wrote {REPORT}")
    for entry in analysis["ablations"]:
        print(f"  {entry['label']:24s} {_effect_cell(entry)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
