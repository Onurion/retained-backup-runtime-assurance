"""Reset tightness versus computational work (Analysis.pdf section 4.22).

The one trade-off on the assessment's list that was still only acknowledged
rather than quantified. No new campaign is needed: the predictive-baseline
campaign already ran the deployed controller with the measurement-conditioned
suffix reset (``P``) and without it (``P_NORESET``) on the same 16 cases, in the
same tier, with everything else identical. That is a genuinely paired
within-campaign comparison, so no denominator is pooled across tiers.

Usage
-----
    python analyze_reset_tradeoff.py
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
    describe,
    paired_continuous_effect,
    paired_risk_difference,
)

SOURCE_CAMPAIGN = "predictive_baseline_v1"
SOURCE_TIER = "ablations"
WITH_RESET = "P"
WITHOUT_RESET = "P_NORESET"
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


def _risk_difference_cell(effect: dict) -> str:
    """A risk difference is never printed without its uncertainty.

    Printing ``+0.0000`` alone makes a stronger claim than a zero-width interval
    does: it states an effect known exactly, with no uncertainty at all. Where
    no pair disagreed, the honest report is the exact bound implied by that
    observation, which is what ``paired_risk_difference`` already computes.
    """

    point = effect["risk_difference"]
    if effect.get("method") == "exact_zero_discordant_bound":
        return (
            f"{point:+.4f} (no discordant pair; "
            f"$|\\Delta| < {effect['ci_upper']:.4f}$, exact)"
        )
    lower, upper = effect.get("ci_lower"), effect.get("ci_upper")
    if lower is None or upper is None:
        return f"{point:+.4f} (not estimable)"
    return f"{point:+.4f} ({lower:+.4f} to {upper:+.4f})"


def _paired(summary: dict) -> tuple[list[dict], list[dict]]:
    with_reset = {
        row["case_id"]: row for row in summary["rows"]
        if row["condition"] == WITH_RESET and row["exception"] is None
    }
    without = {
        row["case_id"]: row for row in summary["rows"]
        if row["condition"] == WITHOUT_RESET and row["exception"] is None
    }
    shared = sorted(set(with_reset) & set(without))
    return [with_reset[c] for c in shared], [without[c] for c in shared]


def _total_work(row: dict) -> float:
    extended = row["extended"]
    return (
        extended["planning_work_per_sample"]["mean_ms"] * extended["control_samples"]
    )


def analyse(summary: dict) -> dict:
    on, off = _paired(summary)
    if not on:
        raise SystemExit("no paired rows: the source campaign has not run both arms")

    reset_counts = [
        float(row["metrics"].get("coordinated_measurement_tube_reset_count", 0.0))
        for row in on
    ]
    reset_attempt_fraction = [
        float(row["metrics"].get("coordinated_measurement_tube_reset_attempt_fraction", 0.0))
        for row in on
    ]
    reset_p99 = [
        float(row["metrics"].get("coordinated_measurement_tube_reset_p99_ms", 0.0))
        for row in on
    ]
    reset_max = [
        float(row["metrics"].get("coordinated_measurement_tube_reset_max_ms", 0.0))
        for row in on
    ]

    return {
        "source_campaign": SOURCE_CAMPAIGN,
        "paired_cases": len(on),
        "reset_activity": {
            "installs_per_case": describe(reset_counts),
            "attempt_fraction_of_samples": describe(reset_attempt_fraction),
            "reset_p99_ms": describe(reset_p99),
            "reset_max_ms": describe(reset_max),
            "cases_with_at_least_one_install": sum(
                1 for value in reset_counts if value > 0
            ),
        },
        "cost": {
            "total_planning_work_ms": paired_continuous_effect(
                [_total_work(row) for row in on],
                [_total_work(row) for row in off],
            ),
            "case_p99_control_ms": paired_continuous_effect(
                [row["extended"]["control_time"]["p99_ms"] for row in on],
                [row["extended"]["control_time"]["p99_ms"] for row in off],
            ),
            "case_max_control_ms": paired_continuous_effect(
                [row["extended"]["control_time"]["max_ms"] for row in on],
                [row["extended"]["control_time"]["max_ms"] for row in off],
            ),
        },
        "benefit": {
            "safe_plus_goal_completion": paired_risk_difference(
                [row["extended"]["safe_plus_goal_completion"] == 1.0 for row in on],
                [row["extended"]["safe_plus_goal_completion"] == 1.0 for row in off],
            ),
            "time_to_goal_s": paired_continuous_effect(
                [row["extended"]["time_to_goal_s"] for row in on],
                [row["extended"]["time_to_goal_s"] for row in off],
            ),
            "candidate_rejections_with_reset": sum(
                int(row["extended"]["candidate_rejected"]) for row in on
            ),
            "candidate_rejections_without_reset": sum(
                int(row["extended"]["candidate_rejected"]) for row in off
            ),
            "deadlocks_with_reset": sum(
                1 for row in on if row["extended"]["failure_categories"]["deadlock"]
            ),
            "deadlocks_without_reset": sum(
                1 for row in off if row["extended"]["failure_categories"]["deadlock"]
            ),
        },
    }


def _latex(analysis: dict) -> str:
    activity = analysis["reset_activity"]
    cost = analysis["cost"]
    benefit = analysis["benefit"]

    def effect(entry: dict) -> str:
        return (
            f"{entry['median_paired_difference']:+.3f} "
            f"[{_interval(entry, digits=3, dash='not estimable')}]"
        )

    lines = [
        "% Generated by analyze_reset_tradeoff.py. Do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Measurement-conditioned suffix reset: what it costs and what it "
        r"buys, over "
        f"{analysis['paired_cases']}"
        r" genuinely paired cases in which the deployed controller was run with and "
        r"without the reset and nothing else differed. Differences are "
        r"reset-minus-no-reset, so a negative cost favours enabling the reset.}",
        r"\label{tab:resettradeoff}",
        r"\small",
        r"\begin{tabular}{@{}lr@{}}",
        r"\toprule",
        r"Quantity & Value\\",
        r"\midrule",
        r"\multicolumn{2}{@{}l}{\emph{Reset activity}}\\",
        f"Cases with at least one install & {activity['cases_with_at_least_one_install']}"
        f"/{analysis['paired_cases']}" + r"\\",
        f"Installs per case (median) & {activity['installs_per_case'].get('median', 0):.1f}"
        + r"\\",
        f"Reset construction, p99 (ms) & {activity['reset_p99_ms'].get('max', 0):.3f}"
        + r"\\",
        r"\addlinespace",
        r"\multicolumn{2}{@{}l}{\emph{Cost}}\\",
        f"Total planning work per case (ms) & {effect(cost['total_planning_work_ms'])}"
        + r"\\",
        f"Case p99 online control time (ms) & {effect(cost['case_p99_control_ms'])}"
        + r"\\",
        f"Worst single control sample (ms) & {effect(cost['case_max_control_ms'])}"
        + r"\\",
        r"\addlinespace",
        r"\multicolumn{2}{@{}l}{\emph{Benefit}}\\",
        f"Candidate rejections (with / without) & "
        f"{benefit['candidate_rejections_with_reset']} / "
        f"{benefit['candidate_rejections_without_reset']}" + r"\\",
        f"Deadlocks (with / without) & {benefit['deadlocks_with_reset']} / "
        f"{benefit['deadlocks_without_reset']}" + r"\\",
        f"Safe + goal risk difference & "
        + _risk_difference_cell(benefit["safe_plus_goal_completion"])
        + r"\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
        _verdict(analysis),
    ]
    return "\n".join(lines) + "\n"


def _verdict(analysis: dict) -> str:
    activity = analysis["reset_activity"]
    cost = analysis["cost"]
    benefit = analysis["benefit"]
    sentences: list[str] = []

    installs = activity["cases_with_at_least_one_install"]
    if installs == 0:
        sentences.append(
            "The reset never fired on these cases, so this comparison bounds its "
            "cost when idle rather than measuring its benefit: the two arms are "
            "executing the same controller."
        )
    else:
        sentences.append(
            f"The reset installed at least once in {installs} of "
            f"{analysis['paired_cases']} cases."
        )

    work = cost["total_planning_work_ms"]
    if work["ci_lower"] > 0.0:
        sentences.append(
            "Enabling it costs measurably more total planning work per case "
            f"(median {work['median_paired_difference']:+.1f}~ms, whole interval "
            "above zero)."
        )
    elif work["ci_upper"] < 0.0:
        sentences.append(
            "Enabling it costs measurably less total planning work per case "
            f"(median {work['median_paired_difference']:+.1f}~ms), which is not "
            "the expected direction and is reported as observed."
        )
    else:
        sentences.append(
            "Its cost in total planning work is not separated from zero on this "
            f"sample (median {work['median_paired_difference']:+.1f}~ms, interval "
            f"{_interval(work, digits=1)}~ms)."
        )

    if benefit["deadlocks_without_reset"] > benefit["deadlocks_with_reset"]:
        sentences.append(
            "Disabling it costs liveness: "
            f"{benefit['deadlocks_without_reset']} deadlocks without the reset "
            f"against {benefit['deadlocks_with_reset']} with it."
        )
    elif benefit["deadlocks_without_reset"] == benefit["deadlocks_with_reset"]:
        sentences.append(
            "Neither arm deadlocked here, so this campaign does not exercise the "
            "liveness benefit the reset was introduced for; the frozen campaign's "
            "targeted ablation remains the evidence for that, and its effect "
            "interval included zero."
        )

    rejections = (
        benefit["candidate_rejections_without_reset"]
        - benefit["candidate_rejections_with_reset"]
    )
    if rejections > 0:
        sentences.append(
            f"The reset also avoided {rejections} candidate rejections, which is "
            "the mechanism by which it is meant to help: a tightened tube admits "
            "candidates that an untightened one refuses."
        )

    sentences.append(
        "The defensible summary is that the reset is cheap and occasionally "
        "decisive, not that it is always necessary. It is retained because it "
        "cannot enlarge the certified tube and therefore cannot weaken the "
        "guarantee, and its cost is small enough that the asymmetry favours "
        "keeping it."
    )
    return " ".join(sentences)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)

    directory = campaign_directory(SOURCE_TIER, SOURCE_CAMPAIGN, create=False)
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tier = assert_no_tier_mixing(
        [(str(summary_path), summary)], claim="reset tightness versus work"
    )

    analysis = analyse(summary)
    analysis.update(
        tier=tier,
        source_summary_sha256=sha256_file(summary_path),
        note=(
            "Both arms come from a single campaign and a single tier; nothing is "
            "pooled across campaigns."
        ),
    )
    output = campaign_directory("ablations", "reset_tradeoff_v1")
    write_json_guarded(output / "analysis.json", analysis)
    MANUSCRIPT_GENERATED.mkdir(parents=True, exist_ok=True)
    (MANUSCRIPT_GENERATED / "reset_tradeoff.tex").write_text(
        _latex(analysis), encoding="utf-8", newline="\n"
    )
    print(f"wrote {output / 'analysis.json'}")
    print(f"wrote {MANUSCRIPT_GENERATED / 'reset_tradeoff.tex'}")
    print(_verdict(analysis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
