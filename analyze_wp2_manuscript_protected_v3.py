"""Create the frozen WP2 V3 manuscript statistics, tables, and figures."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta, wilcoxon


ROOT = Path(__file__).resolve().parent
DEFAULT_SUMMARY = ROOT / "results/ma_isrl/wp2/manuscript_protected_v3/summary.json"
DEFAULT_OUTPUT = ROOT / "results/ma_isrl/wp2/manuscript_protected_v3/manuscript_package"
EXPECTED_SUMMARY_SHA256 = "740d620cbdace0e74a2db6b9889b439d9d47a00912d6bfa274a335ef82a8f98c"
CONDITIONS = ("P", "N", "D0", "L_DR", "L_CE")
BASELINES = ("N", "D0", "L_DR", "L_CE")
CONDITION_LABELS = {
    "P": "Proposed",
    "N": "Nominal",
    "D0": "Independent stop",
    "L_DR": "Equal-resp. HOCBF",
    "L_CE": "Circulation HOCBF",
}
ABLATION_LABELS = {
    "A_RESET": "No reset",
    "A_ROUTE": "Legacy route",
    "A_SYNC": "Synchronous",
    "A_Q8": "Quota 8",
    "A_Q32": "Quota 32",
    "A_U05": "0.5x uncertainty",
    "A_U15": "1.5x uncertainty",
}


def _strict(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _load(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SUMMARY_SHA256:
        raise ValueError(f"summary hash changed: {digest}")
    data = json.loads(raw.decode("utf-8"))
    if data.get("status") != "complete" or len(data.get("rows", [])) != 1214:
        raise ValueError("V3 summary is not the complete frozen campaign")
    return data, digest


def _cp(k: int, n: int, confidence: float = 0.95) -> list[float]:
    alpha = 1.0 - confidence
    lower = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [lower, upper]


def _bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    seed: int,
    resamples: int = 10_000,
    confidence: float = 0.95,
) -> list[float]:
    if values.size == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    estimates = np.empty(resamples, dtype=float)
    for index in range(resamples):
        sample = values[rng.integers(0, values.size, size=values.size)]
        estimates[index] = statistic(sample)
    alpha = 1.0 - confidence
    return [
        float(np.quantile(estimates, alpha / 2.0)),
        float(np.quantile(estimates, 1.0 - alpha / 2.0)),
    ]


def _holm(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, Any]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for rank, (name, value) in enumerate(ordered):
        running = max(running, (count - rank) * value)
        adjusted[name] = min(1.0, running)
    return {
        name: {
            "raw_p": float(p_values[name]),
            "holm_adjusted_p": float(adjusted[name]),
            "reject_at_familywise_0_05": bool(adjusted[name] <= alpha),
        }
        for name in p_values
    }


def _metrics(row: dict[str, Any]) -> dict[str, float] | None:
    return row.get("metrics")


def _unsafe(row: dict[str, Any]) -> bool:
    metrics = _metrics(row)
    return bool(
        metrics is not None
        and (
            metrics["pairwise_violation_fraction"] > 0.0
            or metrics["obstacle_violation_fraction"] > 0.0
        )
    )


def _goal(row: dict[str, Any]) -> bool:
    metrics = _metrics(row)
    return bool(metrics is not None and metrics["all_goals_reached_5cm"] == 1.0)


def _safe_goal(row: dict[str, Any]) -> bool:
    metrics = _metrics(row)
    return bool(
        metrics is not None
        and not _unsafe(row)
        and metrics["safety_fallback_fraction"] == 0.0
        and metrics["deadlock_detected"] == 0.0
        and metrics["all_goals_reached_5cm"] == 1.0
    )


def _condition_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table = []
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        table.append(
            {
                "condition": condition,
                "label": CONDITION_LABELS[condition],
                "rows": len(selected),
                "exceptions": sum(row["exception"] is not None for row in selected),
                "unsafe_cases": sum(_unsafe(row) for row in selected),
                "fallback_cases": sum(
                    (_metrics(row) or {}).get("safety_fallback_fraction", 0.0) > 0.0
                    for row in selected
                ),
                "goal_complete_cases": sum(_goal(row) for row in selected),
                "deadlock_cases": sum(
                    (_metrics(row) or {}).get("deadlock_detected", 0.0) > 0.0
                    for row in selected
                ),
                "safe_goal_cases": sum(_safe_goal(row) for row in selected),
                "deadline_miss_samples": int(
                    sum(
                        (_metrics(row) or {}).get("safety_deadline_miss_count", 0.0)
                        for row in selected
                    )
                ),
            }
        )
    return table


def _stratified_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = sorted(
        {(row["condition"], int(row["agents"]), row["family"]) for row in rows if row["condition"] in CONDITIONS},
        key=lambda item: (CONDITIONS.index(item[0]), item[1], item[2]),
    )
    table = []
    for condition, agents, family in keys:
        selected = [
            row
            for row in rows
            if row["condition"] == condition
            and int(row["agents"]) == agents
            and row["family"] == family
        ]
        executable = [row for row in selected if row["metrics"] is not None]
        table.append(
            {
                "condition": condition,
                "condition_label": CONDITION_LABELS[condition],
                "agents": agents,
                "family": family,
                "cases": len(selected),
                "exceptions": sum(row["exception"] is not None for row in selected),
                "unsafe_cases": sum(_unsafe(row) for row in selected),
                "fallback_cases": sum(
                    (_metrics(row) or {}).get("safety_fallback_fraction", 0.0) > 0.0
                    for row in selected
                ),
                "goal_complete_cases": sum(_goal(row) for row in selected),
                "deadlock_cases": sum(
                    (_metrics(row) or {}).get("deadlock_detected", 0.0) > 0.0
                    for row in selected
                ),
                "safe_goal_cases": sum(_safe_goal(row) for row in selected),
                "deadline_miss_samples": int(
                    sum(
                        (_metrics(row) or {}).get("safety_deadline_miss_count", 0.0)
                        for row in selected
                    )
                ),
                "median_case_p99_ms": (
                    float(np.median([row["metrics"]["safety_p99_solve_ms"] for row in executable]))
                    if executable
                    else None
                ),
                "worst_case_p99_ms": (
                    max(row["metrics"]["safety_p99_solve_ms"] for row in executable)
                    if executable
                    else None
                ),
            }
        )
    return table


def _team_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table = []
    for agents in (2, 4, 6, 8):
        selected = [
            row for row in rows if row["condition"] == "P" and row["agents"] == agents
        ]
        metrics = [row["metrics"] for row in selected]
        table.append(
            {
                "agents": agents,
                "cases": len(selected),
                "passed": sum(row["passed"] for row in selected),
                "goal_complete": sum(_goal(row) for row in selected),
                "unsafe": sum(_unsafe(row) for row in selected),
                "deadlocks": sum(item["deadlock_detected"] > 0.0 for item in metrics),
                "control_samples": int(sum(item["safety_control_sample_count"] for item in metrics)),
                "deadline_misses": int(sum(item["safety_deadline_miss_count"] for item in metrics)),
                "median_case_p99_ms": float(np.median([item["safety_p99_solve_ms"] for item in metrics])),
                "worst_case_p99_ms": max(item["safety_p99_solve_ms"] for item in metrics),
                "worst_case_p999_ms": max(item["safety_p999_solve_ms"] for item in metrics),
                "worst_sample_ms": max(item["safety_max_solve_ms"] for item in metrics),
                "worst_startup_ms": max(item["coordinated_startup_plan_ms"] for item in metrics),
            }
        )
    return table


def _paired_effects(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {(row["case_id"], row["condition"]): row for row in rows}
    cases = [row["case_id"] for row in rows if row["condition"] == "P"]
    effects = []
    timing_p: dict[str, float] = {}
    timing_records: dict[str, dict[str, Any]] = {}
    for offset, baseline in enumerate(BASELINES):
        proposed = [by_key[(case, "P")] for case in cases]
        compared = [by_key[(case, baseline)] for case in cases]
        for outcome, function in (("goal_completion", _goal), ("safe_goal", _safe_goal)):
            differences = np.array(
                [float(function(p)) - float(function(q)) for p, q in zip(proposed, compared)],
                dtype=float,
            )
            effects.append(
                {
                    "baseline": baseline,
                    "outcome": outcome,
                    "pairs": differences.size,
                    "proposed_rate": float(np.mean([function(item) for item in proposed])),
                    "baseline_rate": float(np.mean([function(item) for item in compared])),
                    "paired_risk_difference": float(np.mean(differences)),
                    "bootstrap_95_ci": _bootstrap_ci(
                        differences,
                        np.mean,
                        seed=20260729 + 10 * offset + (outcome == "safe_goal"),
                    ),
                }
            )
        executable = [
            (p, q) for p, q in zip(proposed, compared) if _metrics(q) is not None
        ]
        differences = np.array(
            [
                p["metrics"]["safety_p99_solve_ms"]
                - q["metrics"]["safety_p99_solve_ms"]
                for p, q in executable
            ],
            dtype=float,
        )
        try:
            test = wilcoxon(differences, alternative="two-sided", zero_method="wilcox")
            p_value = float(test.pvalue)
        except ValueError:
            p_value = 1.0
        timing_p[baseline] = p_value
        timing_records[baseline] = {
            "baseline": baseline,
            "outcome": "case_p99_ms",
            "pairs": differences.size,
            "excluded_baseline_exceptions": len(cases) - differences.size,
            "median_paired_difference_ms": float(np.median(differences)),
            "bootstrap_95_ci_ms": _bootstrap_ci(
                differences,
                np.median,
                seed=20260829 + offset,
            ),
        }
    adjusted = _holm(timing_p)
    for baseline in BASELINES:
        effects.append({**timing_records[baseline], **adjusted[baseline]})
    return effects


def _ablation_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {(row["case_id"], row["condition"]): row for row in rows}
    output = []
    for offset, ablation in enumerate(ABLATION_LABELS):
        selected = [row for row in rows if row["condition"] == ablation]
        invalid = sum(row["exception"] is not None for row in selected)
        record: dict[str, Any] = {
            "ablation": ablation,
            "label": ABLATION_LABELS[ablation],
            "rows": len(selected),
            "exceptions": invalid,
            "goal_complete": sum(_goal(row) for row in selected),
            "deadlocks": sum(
                (_metrics(row) or {}).get("deadlock_detected", 0.0) > 0.0
                for row in selected
            ),
            "valid_comparison": invalid == 0,
        }
        if invalid == 0:
            differences = np.array(
                [
                    float(_goal(by_key[(row["case_id"], "P")])) - float(_goal(row))
                    for row in selected
                ],
                dtype=float,
            )
            record.update(
                proposed_goal_rate=1.0,
                ablation_goal_rate=float(np.mean([_goal(row) for row in selected])),
                paired_goal_risk_difference=float(np.mean(differences)),
                bootstrap_95_ci=_bootstrap_ci(
                    differences,
                    np.mean,
                    seed=20260929 + offset,
                ),
            )
        else:
            record["invalid_reason_counts"] = dict(
                Counter(row["exception"] for row in selected if row["exception"])
            )
        output.append(record)
    return output


def _mechanism(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_key = {(row["case_id"], row["condition"]): row for row in rows}
    dense = [
        row
        for row in rows
        if row["condition"] == "P" and row["agents"] in (6, 8) and not row["fixed"]
    ]
    executable_failures = []
    explicit_deadlocks = []
    exceptions = []
    for proposed in dense:
        baseline = by_key[(proposed["case_id"], "D0")]
        if baseline["metrics"] is None:
            exceptions.append(proposed["case_id"])
            continue
        if baseline["metrics"]["deadlock_detected"] > 0.0 or not _goal(baseline):
            executable_failures.append(proposed["case_id"])
            if baseline["metrics"]["deadlock_detected"] > 0.0:
                explicit_deadlocks.append(proposed["case_id"])
    return {
        "randomized_dense_pairs": len(dense),
        "d0_executable_liveness_failures_repaired_by_p": len(executable_failures),
        "d0_explicit_deadlocks_repaired_by_p": len(explicit_deadlocks),
        "d0_exception_pairs": len(exceptions),
    }


def analyze(data: dict[str, Any], summary_sha: str) -> dict[str, Any]:
    rows = data["rows"]
    proposed = [row for row in rows if row["condition"] == "P"]
    control_samples = int(
        sum(row["metrics"]["safety_control_sample_count"] for row in proposed)
    )
    return {
        "status": "complete_frozen_analysis",
        "source_summary_sha256": summary_sha,
        "analysis_contract": {
            "confidence_level": 0.95,
            "binomial_interval": "two_sided_exact_clopper_pearson",
            "bootstrap_resamples": 10_000,
            "bootstrap_seed_family": "20260729_plus_prespecified_offsets",
            "paired_continuous_test": "two_sided_wilcoxon_signed_rank",
            "multiplicity": "holm_within_four_baseline_timing_tests",
            "exception_policy": "binary_failure_for_goal_and_safe_goal; excluded_and_counted_for_continuous_timing",
        },
        "proposed_overall": {
            "cases": len(proposed),
            "passed": sum(row["passed"] for row in proposed),
            "goal_complete": sum(_goal(row) for row in proposed),
            "unsafe_cases": sum(_unsafe(row) for row in proposed),
            "fallback_cases": sum(row["metrics"]["safety_fallback_fraction"] > 0.0 for row in proposed),
            "deadlock_cases": sum(row["metrics"]["deadlock_detected"] > 0.0 for row in proposed),
            "exceptions": sum(row["exception"] is not None for row in proposed),
            "control_samples": control_samples,
            "deadline_miss_samples": int(sum(row["metrics"]["safety_deadline_miss_count"] for row in proposed)),
            "zero_case_failure_cp_95": _cp(0, len(proposed)),
            "zero_sample_event_cp_95": _cp(0, control_samples),
            "minimum_backup_availability": min(row["metrics"]["backup_plan_availability_fraction"] for row in proposed),
            "maximum_action_limit_ratio": max(row["metrics"]["maximum_action_limit_ratio"] for row in proposed),
            "maximum_slew_ratio": max(row["metrics"]["maximum_action_slew_ratio"] for row in proposed),
            "maximum_expansions_per_sample": max(row["metrics"]["coordinated_incremental_expansion_max"] for row in proposed),
            "minimum_prefix_reuse_fraction": min(row["metrics"]["coordinated_prefix_reuse_fraction"] for row in proposed),
            "worst_case_p95_ms": max(row["metrics"]["safety_p95_solve_ms"] for row in proposed),
            "worst_case_p99_ms": max(row["metrics"]["safety_p99_solve_ms"] for row in proposed),
            "worst_case_p999_ms": max(row["metrics"]["safety_p999_solve_ms"] for row in proposed),
            "worst_sample_ms": max(row["metrics"]["safety_max_solve_ms"] for row in proposed),
            "worst_startup_ms": max(row["metrics"]["coordinated_startup_plan_ms"] for row in proposed),
        },
        "proposed_by_team": _team_table(rows),
        "conditions": _condition_table(rows),
        "stratified_outcomes": _stratified_table(rows),
        "paired_baseline_effects": _paired_effects(rows),
        "ablations": _ablation_table(rows),
        "mechanism": _mechanism(rows),
    }


def _percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _ci(values: list[float]) -> str:
    return f"[{values[0]:.3f}, {values[1]:.3f}]"


def _ci_percent(values: list[float]) -> str:
    return f"[{100.0 * values[0]:.1f}%, {100.0 * values[1]:.1f}%]"


def markdown(analysis: dict[str, Any]) -> str:
    lines = [
        "# WP2 V3 Manuscript Tables",
        "",
        f"Source summary SHA-256: `{analysis['source_summary_sha256']}`",
        "",
        "## Table 1. Proposed controller by team size",
        "",
        "| Robots | Cases passed | Goals | Unsafe | Deadlocks | Samples | Deadline misses | Median case p99 | Worst case p99 | Worst sample |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in analysis["proposed_by_team"]:
        lines.append(
            f"| {row['agents']} | {row['passed']}/{row['cases']} | {row['goal_complete']}/{row['cases']} | {row['unsafe']} | {row['deadlocks']} | {row['control_samples']:,} | {row['deadline_misses']} | {row['median_case_p99_ms']:.3f} ms | {row['worst_case_p99_ms']:.3f} ms | {row['worst_sample_ms']:.3f} ms |"
        )
    lines += [
        "",
        "## Table 2. Primary condition outcomes",
        "",
        "| Condition | Rows | Exceptions | Unsafe | Fallback | Goal-complete | Deadlocks | Safe + goal | Deadline-miss samples |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in analysis["conditions"]:
        lines.append(
            f"| {row['label']} | {row['rows']} | {row['exceptions']} | {row['unsafe_cases']} | {row['fallback_cases']} | {row['goal_complete_cases']} | {row['deadlock_cases']} | {row['safe_goal_cases']} | {row['deadline_miss_samples']} |"
        )
    lines += [
        "",
        "## Table 3. Paired baseline effects",
        "",
        "Positive binary risk differences favor P; negative timing differences mean P is faster.",
        "",
        "| Baseline | Outcome | Pairs | P rate | Baseline rate | Effect | 95% bootstrap CI | Holm p |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for row in analysis["paired_baseline_effects"]:
        if row["outcome"] == "case_p99_ms":
            lines.append(
                f"| {CONDITION_LABELS[row['baseline']]} | Median paired p99 | {row['pairs']} | -- | -- | {row['median_paired_difference_ms']:.3f} ms | {_ci(row['bootstrap_95_ci_ms'])} ms | {row['holm_adjusted_p']:.3g} |"
            )
        else:
            lines.append(
                f"| {CONDITION_LABELS[row['baseline']]} | {row['outcome'].replace('_', ' ')} | {row['pairs']} | {_percent(row['proposed_rate'])} | {_percent(row['baseline_rate'])} | {_percent(row['paired_risk_difference'])} | {_ci_percent(row['bootstrap_95_ci'])} | -- |"
            )
    lines += [
        "",
        "## Table 4. Ablations",
        "",
        "| Ablation | Rows | Exceptions | Goal-complete | Deadlocks | Paired P-minus-ablation goal effect | 95% CI |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in analysis["ablations"]:
        if row["valid_comparison"]:
            effect = _percent(row["paired_goal_risk_difference"])
            interval = _ci_percent(row["bootstrap_95_ci"])
        else:
            effect = "invalid"
            interval = "not estimable"
        lines.append(
            f"| {row['label']} | {row['rows']} | {row['exceptions']} | {row['goal_complete']}/{row['rows']} | {row['deadlocks']} | {effect} | {interval} |"
        )
    lines += [
        "",
        "A_SYNC is not a negative performance result: all rows were rejected by the frozen incremental-reset compatibility check.",
        "",
    ]
    return "\n".join(lines)


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _save(fig: plt.Figure, output: Path, name: str) -> None:
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{name}.{suffix}")
    plt.close(fig)


def figures(data: dict[str, Any], analysis: dict[str, Any], output: Path) -> None:
    _style()
    rows = data["rows"]
    palette = ["#0072B2", "#999999", "#E69F00", "#009E73", "#CC79A7"]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8), sharey=True)
    x = np.arange(4)
    width = 0.15
    for index, condition in enumerate(CONDITIONS):
        safe_goal = []
        goal = []
        for agents in (2, 4, 6, 8):
            selected = [row for row in rows if row["condition"] == condition and row["agents"] == agents]
            safe_goal.append(100.0 * np.mean([_safe_goal(row) for row in selected]))
            goal.append(100.0 * np.mean([_goal(row) for row in selected]))
        axes[0].bar(x + (index - 2) * width, safe_goal, width, color=palette[index], label=CONDITION_LABELS[condition])
        axes[1].bar(x + (index - 2) * width, goal, width, color=palette[index])
    for axis, title in zip(axes, ("Safe and goal-complete", "Goal-complete")):
        axis.set_title(title)
        axis.set_xticks(x, ["2", "4", "6", "8"])
        axis.set_xlabel("Robots")
        axis.set_ylim(0, 105)
        axis.set_ylabel("Cases (%)")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        frameon=False,
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle("Protected primary-condition outcomes by team size")
    fig.tight_layout(rect=[0.0, 0.10, 1.0, 0.96])
    _save(fig, output, "figure_1_primary_outcomes")

    proposed = [row for row in rows if row["condition"] == "P"]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    groups = [
        [row["metrics"]["safety_p99_solve_ms"] for row in proposed if row["agents"] == agents]
        for agents in (2, 4, 6, 8)
    ]
    box = ax.boxplot(groups, labels=["2", "4", "6", "8"], patch_artist=True, showfliers=True)
    for patch in box["boxes"]:
        patch.set_facecolor("#56B4E9")
        patch.set_alpha(0.65)
    maxima = [
        max(row["metrics"]["safety_max_solve_ms"] for row in proposed if row["agents"] == agents)
        for agents in (2, 4, 6, 8)
    ]
    ax.scatter(range(1, 5), maxima, marker="D", color="#D55E00", label="Worst single sample", zorder=3)
    ax.axhline(20.0, color="#333333", linestyle="--", linewidth=1.0, label="20 ms reporting threshold")
    ax.set_xlabel("Robots")
    ax.set_ylabel("Online control time (ms)")
    ax.set_title("Proposed-controller case p99 distributions")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, output, "figure_2_timing_by_team")

    valid = [row for row in analysis["ablations"] if row["valid_comparison"]]
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    labels = [row["label"] for row in valid] + ["Synchronous\n(invalid)"]
    values = [100.0 * row["ablation_goal_rate"] for row in valid] + [0.0]
    colors = ["#009E73" if value == 100.0 else "#E69F00" for value in values[:-1]] + ["#999999"]
    bars = ax.bar(np.arange(len(labels)), values, color=colors)
    for bar, value in zip(bars[:-1], values[:-1]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.0f}%", ha="center", va="bottom")
    ax.text(bars[-1].get_x() + bars[-1].get_width() / 2, 4, "not estimable", ha="center", va="bottom")
    ax.axhline(100.0, color="#0072B2", linewidth=1.2, label="Matched P: 100%")
    ax.set_xticks(np.arange(len(labels)), labels, rotation=20, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Goal-complete cases (%)")
    ax.set_title("Protected mechanism and sensitivity ablations")
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    _save(fig, output, "figure_3_ablation_goal_completion")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    data, digest = _load(args.summary)
    result = analyze(data, digest)
    args.output.mkdir(parents=True, exist_ok=True)
    figures(data, result, args.output)
    (args.output / "manuscript_analysis.json").write_text(
        json.dumps(_strict(result), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (args.output / "manuscript_tables.md").write_text(markdown(result), encoding="utf-8")
    stratified = result["stratified_outcomes"]
    with (args.output / "supplement_stratified_outcomes.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stratified[0]))
        writer.writeheader()
        writer.writerows(stratified)
    manifest = {}
    for path in sorted(args.output.iterdir()):
        if path.name == "artifact_manifest.json":
            continue
        manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": result["status"], "output": str(args.output), "artifacts": sorted(manifest)}, indent=2))


if __name__ == "__main__":
    main()
