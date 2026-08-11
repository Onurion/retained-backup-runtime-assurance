"""Analysis of the 6-DoF SITL campaign and its perturbation sweeps (RM08/RM09).

Two questions, answered on two plants and never pooled:

* RM08 -- what does a rigid-body multirotor do to a certificate written in
  acceleration-command coordinates?
* RM09 -- how much observation delay, command lag and plant/certificate
  mismatch does the certified architecture tolerate?

The ``di_nominal`` condition is the control: it runs the certified plant through
the same harness, and it must complete everywhere. If it does not, the harness
is at fault and nothing else in the table may be read.

Usage
-----
    python analyze_sitl_validation.py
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
from ma_revision.latex import latex_text  # noqa: E402
from ma_revision.sitl import (  # noqa: E402
    MultirotorParams,
    identify_attitude_time_constant,
)
from ma_revision.statistics import case_proportion, describe  # noqa: E402

TIER = "validation"
CAMPAIGN = "sitl_validation_v1"
CONTROL_CONDITION = "di_nominal"
AIRFRAME_CONDITION = "sixdof_nominal"
MANUSCRIPT_GENERATED = ROOT / "artifacts/generated"

#: Human-readable purpose of each condition, so the table is self-describing.
#: Short forms used inside prose, where the full label would not read.
SETTING_LABELS = {
    "di_nominal": "no delay",
    "di_delay_1": "20 ms",
    "di_delay_2": "40 ms",
    "di_delay_4": "80 ms",
    "di_lag_20ms": "20 ms",
    "di_lag_50ms": "50 ms",
    "di_mass_p10": "mass +10 %",
    "di_thrust_m10": "thrust -10 %",
    "di_drag_bias": "drag 0.30 s$^{-1}$",
}

CONDITION_LABELS = {
    "sixdof_nominal": "6-DoF airframe, no other perturbation",
    "di_nominal": "certified plant (control)",
    "di_delay_1": "observation delay, 1 sample (20 ms)",
    "di_delay_2": "observation delay, 2 samples (40 ms)",
    "di_delay_4": "observation delay, 4 samples (80 ms)",
    "di_lag_20ms": "command lag, 20 ms",
    "di_lag_50ms": "command lag, 50 ms",
    "di_mass_p10": "plant mass +10 %",
    "di_thrust_m10": "realised thrust -10 %",
    "di_drag_bias": "unmodelled drag, 0.30 s$^{-1}$",
}


def _by_condition(summary: dict) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in summary["rows"]:
        grouped[row.get("condition", "unknown")].append(row)
    return grouped


def _condition_entry(rows: list[dict]) -> dict:
    executed = [row for row in rows if row.get("plan_valid")]
    completed = [row for row in executed if row.get("outcome") == "completed"]
    exits = [row["tube_exit_step"] for row in executed
             if row.get("tube_exit_step") is not None]
    return {
        "label": CONDITION_LABELS.get(rows[0].get("condition"), ""),
        "plant": rows[0].get("plant", "unknown"),
        "attempted": len(rows),
        "executed": len(executed),
        "completed": len(completed),
        "completion": case_proportion(
            [row.get("outcome") == "completed" for row in executed]
        ).as_dict(),
        "outcomes": dict(sorted(Counter(row.get("outcome") for row in rows).items())),
        "tube_exit_step": describe(sorted(exits)),
        "tracking_error_max": describe(
            sorted(row["tracking_error_max"] for row in executed
                   if row.get("tracking_error_max") is not None)
        ),
        "commanded_jerk_max": describe(
            sorted(row["commanded_jerk_max"] for row in executed
                   if row.get("commanded_jerk_max") is not None)
        ),
        "minimum_pairwise_separation_margin": describe(
            sorted(row["minimum_pairwise_separation_margin"] for row in executed
                   if row.get("minimum_pairwise_separation_margin") is not None)
        ),
    }


def _abstraction_gap(grouped: dict) -> dict:
    """How far the airframe's tracking error sits above the declared bound."""

    airframe = [row for row in grouped.get(AIRFRAME_CONDITION, [])
                if row.get("plan_valid")]
    if not airframe:
        return {}
    bound = float(airframe[0]["certified_process_bound"])
    errors = [row["tracking_error_max"] for row in airframe]
    jerks = [row["commanded_jerk_max"] for row in airframe]
    ratios = [error / bound for error in errors]
    # A ratio of two per-run maxima, which need not occur at the same sample.
    # It is reported as a coarse ratio and is NOT the identified time
    # constant; that comes from a dedicated calibration below.
    ratios_to_jerk = [error / jerk for error, jerk in zip(errors, jerks) if jerk > 0.0]
    calibration = identify_attitude_time_constant(MultirotorParams())
    return {
        "declared_process_bound_mps2": bound,
        "observed_tracking_error_mps2": describe(sorted(errors)),
        "ratio_to_declared_bound": describe(sorted(ratios)),
        "commanded_jerk_mps3": describe(sorted(jerks)),
        "peak_error_to_peak_jerk_ratio_s": describe(sorted(ratios_to_jerk)),
        "airframe_calibration": calibration,
        "max_trackable_jerk_mps3": bound / calibration["attitude_time_constant_s"],
        "safety_margin_preserved": all(
            row.get("minimum_pairwise_separation_margin", -1.0) > 0.0
            for row in airframe
        ),
        "note": (
            "The tracking error is the acceleration the airframe failed to "
            "deliver within one sample, not a position error. Physical "
            "separation was never lost in these runs; what fails is the "
            "certificate's applicability, because the velocity tube is sized "
            "for a process bound the airframe exceeds."
        ),
    }


def _tolerance_boundaries(table: dict) -> dict:
    """Largest tolerated and smallest refused setting on each perturbation axis."""

    axes = {
        "observation_delay": ["di_nominal", "di_delay_1", "di_delay_2", "di_delay_4"],
        "command_lag": ["di_nominal", "di_lag_20ms", "di_lag_50ms"],
    }
    boundaries = {}
    for axis, ordered in axes.items():
        tolerated, refused = None, None
        for name in ordered:
            entry = table.get(name)
            if entry is None or not entry["executed"]:
                continue
            if entry["completed"] == entry["executed"]:
                tolerated = name
            elif refused is None:
                refused = name
        boundaries[axis] = {
            "largest_fully_tolerated": tolerated,
            "smallest_fully_refused": refused,
        }
    graded = {
        name: entry["completed"]
        for name, entry in table.items()
        if name in ("di_mass_p10", "di_thrust_m10", "di_drag_bias")
    }
    boundaries["graded_mismatch_completions"] = graded
    return boundaries


def analyse(summary: dict) -> dict:
    grouped = _by_condition(summary)
    table = {name: _condition_entry(rows) for name, rows in grouped.items()}
    control = table.get(CONTROL_CONDITION, {})
    return {
        "conditions": table,
        "control_condition": CONTROL_CONDITION,
        "control_is_clean": bool(
            control and control["executed"] and control["completed"] == control["executed"]
        ),
        "abstraction_gap": _abstraction_gap(grouped),
        "tolerance_boundaries": _tolerance_boundaries(table),
        "claim_boundary": summary.get("claim_boundary"),
        "pooling_policy": (
            "The 6-DoF and certified-plant conditions answer different questions "
            "and are never pooled. Perturbation rows are read only if the "
            "certified-plant control completed every case."
        ),
    }


def _exit_sample_cell(summary: dict) -> str:
    """Report the exit sample as a constant when it is one.

    Calling an invariant a median invites the reader to imagine a spread that
    does not exist. Where every run exits at the same sample the cell prints
    that number and the caption says it is constant; only a genuine spread is
    summarised by a median, and then the range is shown with it.
    """

    if not summary.get("count"):
        return "---"
    low, high = summary["min"], summary["max"]
    if low == high:
        return f"{low:.0f}"
    return f"{summary['median']:.0f} [{low:.0f}--{high:.0f}]"


def _exit_sample_phrase(summary: dict) -> str:
    """Prose form of the exit sample, constant where the data are constant."""

    if not summary.get("count"):
        return "no recorded sample"
    low, high = summary["min"], summary["max"]
    if low == high:
        return f"exactly sample {low:.0f} in every case"
    return f"a median of {summary['median']:.0f} samples (range {low:.0f}--{high:.0f})"


def _latex(analysis: dict) -> str:
    table = analysis["conditions"]
    gap = analysis["abstraction_gap"]
    order = [name for name in CONDITION_LABELS if name in table]

    lines = [
        "% Generated by analyze_sitl_validation.py. Do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Software 6-DoF multirotor validation and perturbation "
        r"tolerance. ``Completed'' means the run held a certified continuation "
        r"for its whole horizon; ``tube exit'' means the state left the "
        r"certified tube, after which the retained suffix is no longer "
        r"certified from the true state and the run is stopped because the "
        r"theorem has ceased to hold --- not because a certified recovery was "
        r"executed. A single exit sample is printed where every run exits at "
        r"the same sample; a median with its range is printed only where the "
        r"exit sample genuinely varies. The certified-plant row is the control: "
        r"the same harness, the same commands, the double integrator the "
        r"certificate assumes. Results describe this software harness and are "
        r"not hardware validation.}",
        r"\label{tab:sitl}",
        r"\small",
        r"\begin{tabular}{@{}llrrr@{}}",
        r"\toprule",
        r"Condition & Plant & Completed & Tube exit sample & Max tracking "
        r"error (m/s$^2$)\\",
        r"\midrule",
    ]
    for name in order:
        entry = table[name]
        error = entry["tracking_error_max"].get("median")
        plant = "6-DoF" if entry["plant"] == "sixdof" else "certified"
        lines.append(
            f"{latex_text(entry['label'])} & {plant} & "
            f"{entry['completed']}/{entry['executed']} & "
            + _exit_sample_cell(entry["tube_exit_step"])
            + " & "
            + (f"{error:.4f}" if error is not None else "---")
            + r"\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    lines.append(_verdict(analysis))
    return "\n".join(lines) + "\n"


def _verdict(analysis: dict) -> str:
    gap = analysis["abstraction_gap"]
    bounds = analysis["tolerance_boundaries"]
    table = analysis["conditions"]
    sentences: list[str] = []

    if not analysis["control_is_clean"]:
        return (
            "The certified-plant control did not complete every case, so the "
            "harness is not validated and no perturbation result is reported."
        )
    control = table[CONTROL_CONDITION]
    sentences.append(
        "The control condition completes "
        f"{control['completed']} of {control['executed']} cases: run through the "
        "same harness with the plant the certificate assumes, the architecture "
        "behaves as certified, so the harness itself is not the source of any "
        "failure below."
    )

    if gap:
        ratio = gap["ratio_to_declared_bound"]
        sentences.append(
            "Against the 6-DoF airframe the acceleration missed within a sample "
            f"reaches a median of "
            f"{gap['observed_tracking_error_mps2'].get('median', float('nan')):.2f}~m/s$^2$ "
            f"against a declared process bound of "
            f"{gap['declared_process_bound_mps2']:.2f}~m/s$^2$ --- a factor of "
            f"{ratio.get('median', float('nan')):.0f} --- and every case leaves "
            "the certified tube, at "
            + _exit_sample_phrase(table[AIRFRAME_CONDITION]["tube_exit_step"])
            + "."
        )
        tau = gap.get("airframe_calibration", {}).get("attitude_time_constant_s")
        if tau:
            sentences.append(
                "A separate calibration of the same airframe identifies an "
                f"effective attitude time constant of {tau:.2f}~s, giving a "
                "maximum trackable commanded jerk of "
                f"{gap['max_trackable_jerk_mps3']:.2f}~m/s$^3$ at this process "
                "bound, against a median commanded jerk of "
                f"{gap['commanded_jerk_mps3'].get('median', float('nan')):.1f}~m/s$^3$ "
                "in the evaluated plans."
            )

    delay = bounds.get("observation_delay", {})
    if delay.get("largest_fully_tolerated") and delay.get("smallest_fully_refused"):
        sentences.append(
            "On the certified plant, observation delay is tolerated completely "
            f"at {latex_text(SETTING_LABELS[delay['largest_fully_tolerated']])} "
            "and refused completely at "
            f"{latex_text(SETTING_LABELS[delay['smallest_fully_refused']])}."
        )
    lag = bounds.get("command_lag", {})
    if lag.get("largest_fully_tolerated") and lag.get("smallest_fully_refused"):
        sentences.append(
            "Command lag is tolerated at "
            f"{latex_text(SETTING_LABELS[lag['largest_fully_tolerated']])} and refused at "
            f"{latex_text(SETTING_LABELS[lag['smallest_fully_refused']])}."
        )
    graded = bounds.get("graded_mismatch_completions", {})
    if graded:
        described = ", ".join(
            f"{latex_text(SETTING_LABELS[name])} {count}/{table[name]['executed']}"
            for name, count in graded.items()
        )
        sentences.append(
            "Parameter mismatch is graded rather than sharp --- " + described +
            " --- and is reported as a partial tolerance rather than a threshold."
        )

    sentences.append(
        "These are measurements of a software harness with a declared, "
        "unidentified airframe; the interpretation is in the text."
    )
    return " ".join(sentences)


def _markdown(analysis: dict) -> str:
    lines = ["# 6-DoF SITL validation and perturbation tolerance\n",
             f"> {analysis['pooling_policy']}\n",
             f"> Control clean: {analysis['control_is_clean']}\n",
             "\n| Condition | Plant | Completed | Executed | Exit sample | Max tracking err |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name, entry in analysis["conditions"].items():
        lines.append(
            f"| {name} | {entry['plant']} | {entry['completed']} | {entry['executed']} | "
            f"{_exit_sample_cell(entry['tube_exit_step'])} | "
            f"{entry['tracking_error_max'].get('median', '-')} |"
        )
    lines.append("\n## Abstraction gap\n")
    for key, value in analysis["abstraction_gap"].items():
        lines.append(f"- **{key}**: {value}")
    lines.append("\n## Tolerance boundaries\n")
    lines.append(f"```\n{json.dumps(analysis['tolerance_boundaries'], indent=2)}\n```")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)

    directory = campaign_directory(TIER, CAMPAIGN, create=False)
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tier = assert_no_tier_mixing(
        [(str(summary_path), summary)], claim="6-DoF SITL validation"
    )

    analysis = analyse(summary)
    analysis.update(
        tier=tier,
        source_summary_sha256=sha256_file(summary_path),
        provenance=summary["provenance"],
        airframe=summary.get("airframe"),
    )
    write_json_guarded(directory / "analysis.json", analysis)
    (directory / "sitl_report.md").write_text(
        _markdown(analysis), encoding="utf-8", newline="\n"
    )
    MANUSCRIPT_GENERATED.mkdir(parents=True, exist_ok=True)
    (MANUSCRIPT_GENERATED / "sitl.tex").write_text(
        _latex(analysis), encoding="utf-8", newline="\n"
    )
    print(f"wrote {directory / 'analysis.json'}")
    print(f"wrote {MANUSCRIPT_GENERATED / 'sitl.tex'}")
    print(_verdict(analysis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
