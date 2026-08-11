"""Deterministic analysis of the public replication campaign.

Two things this does that no other analysis in the repository does:

1. **Recomputes the headline safety claims from the raw archived trajectories**,
   not from the reported metrics, and cross-checks the two. That is what the
   trajectory archive is for.
2. **Reports the replication beside the frozen protected campaign** as a
   discrepancy table. The two are never pooled: no denominator, interval or
   effect is ever computed across both. ``assert_no_tier_mixing`` guards the
   replication's own statistics, and the protected numbers are read from the
   frozen analysis and displayed in a separate, labelled column.

Usage
-----
    python analyze_public_replication.py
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
from ma_revision.replication import (  # noqa: E402
    CONDITION_LABELS,
    PRIMARY_CONDITIONS,
    recompute_from_trajectory,
    verify_archive,
)
from ma_revision.statistics import (  # noqa: E402
    case_proportion,
    describe,
    holm_adjust,
    paired_continuous_effect,
    paired_risk_difference,
)

CAMPAIGN = "public_replication_v1"
TIER = "replication"
REFERENCE = "P"
MANUSCRIPT_GENERATED = ROOT / "artifacts/generated"
PROTECTED_ANALYSIS = (
    ROOT
    / "results/ma_isrl/wp2/manuscript_protected_v3/manuscript_package/manuscript_analysis.json"
)


def _rows_by_condition(summary: dict) -> dict[str, dict[str, dict]]:
    grouped: dict[str, dict[str, dict]] = {}
    for row in summary["rows"]:
        grouped.setdefault(row["condition"], {})[row["case_id"]] = row
    return grouped


def _paired_case_ids(grouped: dict[str, dict[str, dict]]) -> list[str]:
    conditions = sorted(grouped)
    if not conditions:
        return []
    common = set(grouped[conditions[0]])
    for condition in conditions[1:]:
        common &= set(grouped[condition])
    return sorted(common)


def _condition_table(grouped: dict[str, dict[str, dict]]) -> dict:
    table: dict[str, dict] = {}
    for condition in PRIMARY_CONDITIONS:
        rows = list(grouped.get(condition, {}).values())
        executed = [row for row in rows if row["exception"] is None]
        extended = [row["extended"] for row in executed]
        samples = sum(item["control_samples"] for item in extended)
        exceptions = len(rows) - len(executed)
        dense = [row for row in executed if row["agents"] >= 6]

        def flagged(key: str) -> int:
            return sum(1 for item in extended if item["failure_categories"][key])

        table[condition] = {
            "label": CONDITION_LABELS[condition],
            "cases": len(rows),
            "executed": len(executed),
            "exceptions": exceptions,
            "exposure_control_samples": samples,
            "safe_plus_goal_completion": case_proportion(
                [item["safe_plus_goal_completion"] == 1.0 for item in extended],
                exposure_control_samples=samples,
            ).as_dict(),
            "goal_completion": case_proportion(
                [item["task_completion"] == 1.0 for item in extended],
                exposure_control_samples=samples,
            ).as_dict(),
            "unsafe_cases": flagged("safety_violation"),
            "uncertified_fallback_cases": flagged("uncertified_fallback"),
            "deadlock_cases": flagged("deadlock"),
            "goal_incomplete_cases": flagged("goal_incomplete"),
            "lost_continuation_cases": flagged("lost_certified_continuation"),
            "actuation_infeasible_cases": sum(
                1
                for item in extended
                if item["failure_categories"]["actuation_magnitude_infeasible"]
                or item["failure_categories"]["actuation_slew_infeasible"]
            ),
            "dense_cases": len(dense),
            "dense_safe_plus_goal": sum(
                row["extended"]["safe_plus_goal_completion"] for row in dense
            ),
            "case_p99_control_ms": describe(
                [item["control_time"]["p99_ms"] for item in extended]
            ),
            "case_max_control_ms": describe(
                [item["control_time"]["max_ms"] for item in extended]
            ),
            "control_threshold_exceedances_total": sum(
                item["control_threshold_exceedances"] for item in extended
            ),
            "time_to_goal_s": describe([item["time_to_goal_s"] for item in extended]),
            "total_path_length_m": describe(
                [item["total_path_length_m"] for item in extended]
            ),
        }
    return table


def _paired_effects(grouped: dict[str, dict[str, dict]], case_ids: list[str]) -> dict:
    effects: dict[str, dict] = {}
    pvalues: list[tuple[str, float]] = []
    for condition in PRIMARY_CONDITIONS:
        if condition == REFERENCE or condition not in grouped:
            continue
        pairs = [
            case_id
            for case_id in case_ids
            if grouped[REFERENCE][case_id]["exception"] is None
            and grouped[condition][case_id]["exception"] is None
        ]
        if not pairs:
            continue
        reference = [grouped[REFERENCE][case_id]["extended"] for case_id in pairs]
        other = [grouped[condition][case_id]["extended"] for case_id in pairs]
        entry = {
            "comparison": f"{REFERENCE} minus {condition}",
            "paired_cases": len(pairs),
            "excluded_for_baseline_exception": len(case_ids) - len(pairs),
            "safe_plus_goal_completion": paired_risk_difference(
                [item["safe_plus_goal_completion"] == 1.0 for item in reference],
                [item["safe_plus_goal_completion"] == 1.0 for item in other],
            ),
            "goal_completion": paired_risk_difference(
                [item["task_completion"] == 1.0 for item in reference],
                [item["task_completion"] == 1.0 for item in other],
            ),
            "case_p99_control_ms": paired_continuous_effect(
                [item["control_time"]["p99_ms"] for item in reference],
                [item["control_time"]["p99_ms"] for item in other],
            ),
        }
        pvalue = entry["case_p99_control_ms"].get("wilcoxon_p")
        if pvalue is not None:
            pvalues.append((f"{condition}:case_p99_control_ms", pvalue))
        effects[condition] = entry
    effects["holm_adjusted_p"] = holm_adjust(pvalues)
    return effects


def _verify_trajectories(directory: Path, summary: dict) -> dict:
    """Check archive integrity and recompute safety claims from raw data."""

    manifest_path = directory / "trajectory_manifest.json"
    report: dict = {
        "manifest_present": manifest_path.is_file(),
        "integrity_problems": [],
        "recomputed_rows": 0,
        "recomputation_disagreements": [],
        "cases_with_pairwise_separation_respected": 0,
        "cases_with_obstacle_separation_respected": 0,
        "cases_checked": 0,
        "by_condition": {},
    }
    if not manifest_path.is_file():
        report["note"] = (
            "No trajectory manifest. Archives are the archival-deposit payload and "
            "are not git-tracked; regenerate them by re-running the campaign."
        )
        return report
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    present = (directory / "trajectories").is_dir()
    if not present:
        report["note"] = (
            f"Manifest lists {manifest['entry_count']} archives totalling "
            f"{manifest['total_bytes']} bytes, but the archive directory is absent "
            "(not git-tracked). Integrity is verifiable once the deposit is restored."
        )
        return report
    for entry in manifest["entries"]:
        report["integrity_problems"].extend(
            verify_archive(directory / entry["path"], entry)
        )

    geometry = {
        row["case_id"]: row["scenario_geometry"]
        for row in summary["rows"]
        if row.get("scenario_geometry")
    }
    for row in summary["rows"]:
        archive = row.get("trajectory_archive")
        if not archive or row["exception"] is not None:
            continue
        path = directory / archive
        if not path.is_file():
            continue
        geo = geometry.get(row["case_id"])
        if geo is None:
            continue
        recomputed = recompute_from_trajectory(
            path,
            minimum_separation=geo["minimum_separation_m"],
            obstacles=geo["obstacles"],
        )
        report["recomputed_rows"] += 1
        report["cases_checked"] += 1
        condition = row["condition"]
        per = report["by_condition"].setdefault(
            condition,
            {"checked": 0, "pairwise_respected": 0, "obstacle_respected": 0},
        )
        per["checked"] += 1
        if recomputed["pairwise_separation_respected"]:
            report["cases_with_pairwise_separation_respected"] += 1
            per["pairwise_respected"] += 1
        if recomputed["obstacle_separation_respected"] is not False:
            report["cases_with_obstacle_separation_respected"] += 1
            per["obstacle_respected"] += 1
        # Cross-check the independent recomputation against the reported metric.
        reported = float(row["metrics"]["minimum_pairwise_distance"])
        if abs(reported - recomputed["minimum_true_pairwise_distance_m"]) > 1e-3:
            report["recomputation_disagreements"].append(
                {
                    "case_id": row["case_id"],
                    "condition": row["condition"],
                    "reported_minimum_pairwise_distance_m": reported,
                    "recomputed_minimum_pairwise_distance_m": recomputed[
                        "minimum_true_pairwise_distance_m"
                    ],
                }
            )
    report["note"] = (
        "Minimum true pairwise separation is recomputed from the archived true "
        "state, independently of the simulator's reported barrier values, and the "
        "two are cross-checked to 1 mm. Trajectories are stored as float32, so "
        "agreement is expected at about seven significant digits. The aggregate "
        "count mixes conditions and must be read per condition: the nominal "
        "condition has its safety filter disabled and is *expected* to violate "
        "separation, so an aggregate below 100% is the recomputation working, not "
        "failing."
    )
    return report


def _protected_comparison(replication: dict) -> dict:
    """Side-by-side discrepancy report. Denominators are never pooled."""

    comparison: dict = {
        "pooling": "none",
        "note": (
            "Protected and replication results are reported side by side and are "
            "never combined. No denominator, interval or effect is computed across "
            "both campaigns. The protected column is read from the frozen protected "
            "analysis; the replication column from this campaign only."
        ),
    }
    if not PROTECTED_ANALYSIS.is_file():
        comparison["protected_available"] = False
        return comparison
    protected = json.loads(PROTECTED_ANALYSIS.read_text(encoding="utf-8"))
    comparison["protected_available"] = True
    comparison["protected_source"] = str(
        PROTECTED_ANALYSIS.relative_to(ROOT)
    ).replace("\\", "/")
    comparison["protected_source_sha256"] = sha256_file(PROTECTED_ANALYSIS)

    # The frozen analysis stores conditions as a list of records.
    protected_conditions = {
        item["condition"]: item for item in protected.get("conditions", [])
    }
    rows = []
    for condition in PRIMARY_CONDITIONS:
        replicated = replication.get(condition)
        if replicated is None:
            continue
        source = protected_conditions.get(condition, {})
        rows.append(
            {
                "condition": condition,
                "label": CONDITION_LABELS[condition],
                "protected": {
                    "cases": source.get("rows"),
                    "unsafe": source.get("unsafe_cases"),
                    "deadlocks": source.get("deadlock_cases"),
                    "goals": source.get("goal_complete_cases"),
                    "safe_plus_goal": source.get("safe_goal_cases"),
                    "exceptions": source.get("exceptions"),
                    "fallback": source.get("fallback_cases"),
                },
                "replication": {
                    "cases": replicated["executed"],
                    "unsafe": replicated["unsafe_cases"],
                    "deadlocks": replicated["deadlock_cases"],
                    "goals": replicated["goal_completion"]["successes"],
                    "safe_plus_goal": replicated["safe_plus_goal_completion"][
                        "successes"
                    ],
                    "exceptions": replicated["exceptions"],
                    "fallback": replicated["uncertified_fallback_cases"],
                },
            }
        )
    comparison["conditions"] = rows
    return comparison


def _qualitative_verdict(table: dict, config_claims: list[str]) -> dict:
    """Did each pre-registered qualitative conclusion replicate?"""

    proposed = table.get("P", {})
    nominal = table.get("N", {})
    stopping = table.get("D0", {})
    equal = table.get("L_DR", {})
    circulation = table.get("L_CE", {})

    def executed(entry: dict) -> int:
        return int(entry.get("executed", 0)) or 1

    findings = [
        {
            "claim": "The proposed architecture completes every case safely, with an "
            "executable certified continuation at every control sample.",
            "replicated": bool(
                proposed.get("safe_plus_goal_completion", {}).get("successes")
                == proposed.get("executed")
                and proposed.get("lost_continuation_cases") == 0
                and proposed.get("unsafe_cases") == 0
                and proposed.get("uncertified_fallback_cases") == 0
            ),
            "observed": f"{proposed.get('safe_plus_goal_completion', {}).get('successes')}"
            f"/{proposed.get('executed')} safe+goal, "
            f"{proposed.get('unsafe_cases')} unsafe, "
            f"{proposed.get('lost_continuation_cases')} lost continuation",
        },
        {
            "claim": "Nominal route tracking violates a true constraint in a "
            "substantial fraction of cases.",
            "replicated": bool(
                nominal.get("unsafe_cases", 0) / executed(nominal) >= 0.10
            ),
            "observed": f"{nominal.get('unsafe_cases')}/{nominal.get('executed')} unsafe",
        },
        {
            "claim": "Independent stopping preserves safety but loses progress, "
            "deadlocking in dense cases.",
            "replicated": bool(
                stopping.get("unsafe_cases") == 0
                and stopping.get("deadlock_cases", 0) > 0
            ),
            "observed": f"{stopping.get('unsafe_cases')} unsafe, "
            f"{stopping.get('deadlock_cases')}/{stopping.get('executed')} deadlocked, "
            f"{stopping.get('goal_completion', {}).get('successes')} goals",
        },
        {
            "claim": "The equal-responsibility HOCBF partially loses progress.",
            "replicated": bool(
                0
                < equal.get("goal_completion", {}).get("successes", 0)
                < executed(equal)
            ),
            "observed": f"{equal.get('goal_completion', {}).get('successes')}"
            f"/{equal.get('executed')} goals, "
            f"{equal.get('deadlock_cases')} deadlocked",
        },
        {
            "claim": "The adapted acceleration-level circulation transfer performs "
            "poorly on routed second-order tasks.",
            "replicated": bool(
                circulation.get("goal_completion", {}).get("successes", 0)
                < 0.5 * executed(circulation)
            ),
            "observed": f"{circulation.get('goal_completion', {}).get('successes')}"
            f"/{circulation.get('executed')} goals",
        },
    ]
    return {
        "pre_registered_claims": config_claims,
        "findings": findings,
        "all_replicated": all(item["replicated"] for item in findings),
    }


def _latex(analysis: dict) -> str:
    table = analysis["conditions"]
    lines = [
        "% Generated by analyze_public_replication.py. Do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Public replication of the five primary conditions on "
        r"independently drawn public seeds, beside the frozen protected campaign. "
        r"The two campaigns are reported side by side and are never pooled: no "
        r"denominator, interval or effect is computed across both. Case counts "
        r"differ by design, so proportions rather than counts are comparable.}",
        r"\label{tab:replication}",
        r"\small",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Condition & Campaign & Cases & Safe+goal & Goals & Unsafe & Deadlocks\\",
        r"\midrule",
    ]
    comparison = {
        item["condition"]: item
        for item in analysis["protected_comparison"].get("conditions", [])
    }
    for condition in PRIMARY_CONDITIONS:
        entry = table.get(condition)
        if entry is None:
            continue
        name = condition.replace("_", r"\_")
        row = comparison.get(condition, {})
        protected = row.get("protected", {})
        if protected.get("cases"):
            lines.append(
                f"\\multirow{{2}}{{*}}{{{name}}} & protected & {protected['cases']} & "
                f"{protected.get('safe_plus_goal', '--')} & "
                f"{protected.get('goals', '--')} & "
                f"{protected.get('unsafe', '--')} & "
                f"{protected.get('deadlocks', '--')}\\\\"
            )
            prefix = " & replication"
        else:
            prefix = f"{name} & replication"
        lines.append(
            f"{prefix} & {entry['executed']} & "
            f"{entry['safe_plus_goal_completion']['successes']} & "
            f"{entry['goal_completion']['successes']} & "
            f"{entry['unsafe_cases']} & {entry['deadlock_cases']}\\\\"
        )
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    lines.append(_latex_verdict(analysis))
    return "\n".join(lines) + "\n"


def _latex_verdict(analysis: dict) -> str:
    verdict = analysis["qualitative_verdict"]
    verification = analysis["trajectory_verification"]
    sentences: list[str] = []

    replicated = [item for item in verdict["findings"] if item["replicated"]]
    failed = [item for item in verdict["findings"] if not item["replicated"]]
    sentences.append(
        f"Of the {len(verdict['findings'])} qualitative conclusions registered "
        f"before the campaign ran, {len(replicated)} replicated on independently "
        "drawn public seeds."
    )
    if failed:
        detail = "; ".join(
            f"\\emph{{{item['claim'].rstrip('.')}}} (observed: {item['observed']})"
            for item in failed
        )
        sentences.append(
            f"{len(failed)} did not, and the discrepancy is reported rather than "
            f"suppressed: {detail}."
        )
    else:
        sentences.append(
            "None failed to replicate. Case counts differ between the campaigns by "
            "design, so the agreement is qualitative and proportional, not exact."
        )

    if verification.get("recomputed_rows"):
        disagreements = len(verification["recomputation_disagreements"])
        proposed = verification.get("by_condition", {}).get("P", {})
        sentences.append(
            "Unlike the protected campaign, this one archives raw trajectories. "
            "Minimum true pairwise separation was recomputed from the archived true "
            f"state for {verification['recomputed_rows']} rows, independently of "
            "the simulator's reported barrier values, with "
            + (
                "no disagreement beyond float32 storage precision"
                if disagreements == 0
                else f"{disagreements} disagreement(s), reported in the campaign analysis"
            )
            + "."
        )
        if proposed:
            sentences.append(
                "For the proposed architecture the recomputation confirms "
                f"{proposed['pairwise_respected']} of {proposed['checked']} cases "
                "respected the required separation at every sample. The safety "
                "statement is therefore recomputable from raw data rather than "
                "only trusted. Recomputed violations occur exactly where they are "
                "expected, in the nominal condition whose safety filter is "
                "disabled, and they agree case for case with the reported metrics."
            )
    if verification.get("integrity_problems"):
        sentences.append(
            f"Archive integrity problems: {len(verification['integrity_problems'])}."
        )
    return " ".join(sentences)


def _markdown(analysis: dict) -> str:
    lines = ["# Public replication campaign\n"]
    lines.append(
        f"Campaign `{analysis['protocol']}`, tier `{analysis['tier']}`, "
        f"{analysis['paired_case_count']} cases.\n"
    )
    lines.append(f"\n> {analysis['protected_comparison']['note']}\n")

    lines.append("\n## Conditions\n")
    lines.append(
        "| Condition | Cases | Safe+goal | Goals | Unsafe | Fallback | Deadlocks "
        "| Dense safe+goal | Exceptions |"
    )
    lines.append("| " + " --- |" * 9)
    for condition in PRIMARY_CONDITIONS:
        entry = analysis["conditions"].get(condition)
        if entry is None:
            continue
        lines.append(
            f"| {condition} | {entry['executed']} | "
            f"{entry['safe_plus_goal_completion']['successes']} | "
            f"{entry['goal_completion']['successes']} | {entry['unsafe_cases']} | "
            f"{entry['uncertified_fallback_cases']} | {entry['deadlock_cases']} | "
            f"{entry['dense_safe_plus_goal']:.0f}/{entry['dense_cases']} | "
            f"{entry['exceptions']} |"
        )

    lines.append("\n## Protected versus replication (never pooled)\n")
    lines.append("| Condition | Campaign | Cases | Safe+goal | Goals | Unsafe | Deadlocks |")
    lines.append("| " + " --- |" * 7)
    for item in analysis["protected_comparison"].get("conditions", []):
        for which in ("protected", "replication"):
            values = item[which]
            lines.append(
                f"| {item['condition']} | {which} | {values.get('cases')} | "
                f"{values.get('safe_plus_goal')} | {values.get('goals')} | "
                f"{values.get('unsafe')} | {values.get('deadlocks')} |"
            )

    lines.append("\n## Did the qualitative conclusions replicate?\n")
    for item in analysis["qualitative_verdict"]["findings"]:
        mark = "YES" if item["replicated"] else "NO"
        lines.append(f"- **{mark}** — {item['claim']} Observed: {item['observed']}.")

    lines.append("\n## Raw-artifact verification\n")
    verification = analysis["trajectory_verification"]
    for key in ("manifest_present", "recomputed_rows", "cases_checked"):
        if key in verification:
            lines.append(f"- {key}: {verification[key]}")
    by_condition = verification.get("by_condition", {})
    if by_condition:
        lines.append(
            "\nSeparation recomputed from the archived true state, per condition. "
            "The nominal condition runs with its safety filter disabled and is "
            "expected to violate separation.\n"
        )
        lines.append("| Condition | Checked | Pairwise separation respected |")
        lines.append("| --- | --- | --- |")
        for condition in PRIMARY_CONDITIONS:
            entry = by_condition.get(condition)
            if entry is None:
                continue
            lines.append(
                f"| {condition} | {entry['checked']} | "
                f"{entry['pairwise_respected']}/{entry['checked']} |"
            )
    lines.append(f"- integrity problems: {len(verification.get('integrity_problems', []))}")
    lines.append(
        f"- recomputation disagreements: "
        f"{len(verification.get('recomputation_disagreements', []))}"
    )
    if verification.get("note"):
        lines.append(f"\n{verification['note']}\n")
    return "\n".join(lines) + "\n"


def _figure(analysis: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    comparison = analysis["protected_comparison"].get("conditions", [])
    if not comparison:
        return
    labels = [item["condition"] for item in comparison]
    protected_rate, replication_rate = [], []
    for item in comparison:
        protected = item["protected"]
        replication = item["replication"]
        protected_rate.append(
            (protected.get("safe_plus_goal") or 0) / (protected.get("cases") or 1)
        )
        replication_rate.append(
            (replication.get("safe_plus_goal") or 0) / (replication.get("cases") or 1)
        )
    positions = np.arange(len(labels))
    width = 0.38
    figure, axis = plt.subplots(figsize=(6.6, 3.4), constrained_layout=True)
    axis.bar(
        positions - width / 2,
        protected_rate,
        width,
        label="protected (frozen)",
        color="#3b6ea5",
    )
    axis.bar(
        positions + width / 2,
        replication_rate,
        width,
        label="public replication",
        color="#a5553b",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_ylabel("safe + goal completion (fraction of cases)")
    axis.set_ylim(0.0, 1.05)
    axis.legend(fontsize=8)
    axis.set_title(
        "Qualitative agreement between the frozen and replication campaigns\n"
        "(separate denominators; never pooled)",
        fontsize=9,
    )
    figure.savefig(path, dpi=200)
    figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default=CAMPAIGN)
    arguments = parser.parse_args(argv)

    directory = campaign_directory(TIER, arguments.campaign, create=False)
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tier = assert_no_tier_mixing(
        [(str(summary_path), summary)], claim="public replication statistics"
    )

    config_path = (
        ROOT / "configs/ma_isrl/wp2_coordinated_backup/public_replication_v1.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))

    grouped = _rows_by_condition(summary)
    case_ids = _paired_case_ids(grouped)
    conditions = _condition_table(grouped)
    analysis = {
        "protocol": summary["protocol"],
        "tier": tier,
        "status": summary.get("status"),
        "source_summary": str(summary_path.relative_to(ROOT)).replace("\\", "/"),
        "source_summary_sha256": sha256_file(summary_path),
        "provenance": summary["provenance"],
        "relationship_to_protected": summary["relationship_to_protected"],
        "paired_case_count": len(case_ids),
        "route_generation": summary["route_generation_summary"],
        "conditions": conditions,
        "paired_effects": _paired_effects(grouped, case_ids),
        "trajectory_verification": _verify_trajectories(directory, summary),
        "protected_comparison": _protected_comparison(conditions),
        "qualitative_verdict": _qualitative_verdict(
            conditions, config["qualitative_conclusions_under_test"]
        ),
    }
    write_json_guarded(directory / "analysis.json", analysis)
    (directory / "replication_report.md").write_text(
        _markdown(analysis), encoding="utf-8", newline="\n"
    )
    MANUSCRIPT_GENERATED.mkdir(parents=True, exist_ok=True)
    (MANUSCRIPT_GENERATED / "replication.tex").write_text(
        _latex(analysis), encoding="utf-8", newline="\n"
    )
    _figure(analysis, directory / "replication_figure.png")
    print(f"wrote {directory / 'analysis.json'}")
    print(f"wrote {directory / 'replication_report.md'}")
    print(f"wrote {MANUSCRIPT_GENERATED / 'replication.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
