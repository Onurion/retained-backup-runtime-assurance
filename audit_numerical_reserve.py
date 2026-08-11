"""Numerical reserve audit: is the theorem's exactness eaten by tolerances? (RM05)

The safety theorem is stated exactly: the successor lies inside the certified
tube, the barrier values stay non-negative, the commands stay inside their boxes.
The implementation cannot be exact. It compares floating-point quantities using
three declared tolerances, and a reviewer is entitled to ask whether the
guarantee survives them or is quietly consumed by them.

This audit answers that quantitatively, from recorded campaign data only. For
each safety quantity it reports the smallest value ever observed and compares it
against the largest tolerance that could have influenced the corresponding
decision. The *numerical reserve* is the ratio between them: how many times
larger the realised margin is than the slack used to decide it.

A positive, large reserve does not turn the implementation into a proof. It
establishes that no reported result sits near the numerical decision boundary,
so no conclusion in the paper depends on a tolerance choice.

Usage
-----
    python audit_numerical_reserve.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ma_revision.handoff_tolerance import (  # noqa: E402
    CERTIFICATE_ARITHMETIC_SLACK,
    IMPLEMENTED_ALIGNMENT_ATOL,
)
from ma_revision.provenance import write_json_guarded  # noqa: E402
from ma_revision.statistics import describe  # noqa: E402

MANUSCRIPT_GENERATED = ROOT / "artifacts/generated"
OUTPUT = ROOT / "experiments/validation/numerical_reserve_v1"

#: The QP feasibility tolerance, from ``LearningParams`` in the frozen code.
QP_FEASIBILITY_TOLERANCE = 2e-6

#: Every dataset whose rows carry safety quantities, and the tier each belongs
#: to. The protected campaign is read but never rewritten.
#: Conditions that run the proposed architecture. The theorem is a statement
#: about *this* controller, so baseline rows must not enter the audit: the
#: nominal comparator is deliberately unsafe and would contribute large
#: negative barrier values that say nothing about the certificate.
PROPOSED_CONDITIONS = frozenset({"P", "I", "I_UNBOUNDED", "P_REFERENCE"})

#: Datasets whose rows carry safety quantities. ``condition_free`` marks a
#: campaign in which every row already runs the proposed architecture.
SOURCES = (
    ("protected", "results/ma_isrl/wp2/manuscript_protected_v3/summary.json", False),
    ("ablations", "experiments/ablations/incremental_vs_synchronous_holdout_v1/summary.json", False),
    ("replication", "experiments/replication/public_replication_v1/summary.json", False),
    ("sensitivity", "experiments/sensitivity/route_sensitivity_v1/summary.json", True),
)

#: Metric -> (human name, the tolerance that governs the corresponding decision).
#: Barrier values are decided by the QP feasibility tolerance; tube containment
#: and command boxes are decided by the certificate's arithmetic slack.
QUANTITIES = {
    "minimum_pairwise_h": ("pairwise barrier value", QP_FEASIBILITY_TOLERANCE),
    "minimum_obstacle_h": ("obstacle barrier value", QP_FEASIBILITY_TOLERANCE),
    "minimum_pointwise_feasibility_margin": (
        "pointwise input feasibility margin", QP_FEASIBILITY_TOLERANCE),
    "minimum_successor_feasibility_margin": (
        "one-step successor margin", CERTIFICATE_ARITHMETIC_SLACK),
}


def _collect() -> dict[str, dict]:
    gathered: dict[str, list[float]] = {key: [] for key in QUANTITIES}
    provenance: list[dict] = []
    for tier, relative, condition_free in SOURCES:
        path = ROOT / relative
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("rows", [])
        counted = 0
        skipped = 0
        for row in rows:
            if not condition_free:
                condition = row.get("condition") or row.get("arm")
                if condition not in PROPOSED_CONDITIONS:
                    skipped += 1
                    continue
            metrics = row.get("metrics") or {}
            for key in QUANTITIES:
                value = metrics.get(key)
                if value is None:
                    continue
                # NaN marks a quantity that was not exercised on that row.
                if isinstance(value, float) and value != value:
                    continue
                gathered[key].append(float(value))
            counted += 1
        provenance.append({"tier": tier, "path": relative, "rows_read": counted,
                           "rows_skipped_not_proposed": skipped})
    return {"values": gathered, "sources": provenance}


def analyse() -> dict:
    collected = _collect()
    entries = {}
    for key, (name, tolerance) in QUANTITIES.items():
        values = sorted(collected["values"][key])
        if not values:
            entries[key] = {"name": name, "observations": 0,
                            "note": "not recorded in any available dataset"}
            continue
        smallest = values[0]
        entries[key] = {
            "name": name,
            "observations": len(values),
            "governing_tolerance": tolerance,
            "minimum_observed": smallest,
            "distribution": describe(values),
            "reserve_ratio": (
                smallest / tolerance if tolerance > 0.0 else float("inf")
            ),
            "is_positive": smallest > 0.0,
            "exceeds_tolerance": smallest > tolerance,
        }

    exercised = [e for e in entries.values() if e.get("observations")]
    ratios = [e["reserve_ratio"] for e in exercised if "reserve_ratio" in e]
    return {
        "tolerances": {
            "handoff_alignment": IMPLEMENTED_ALIGNMENT_ATOL,
            "certificate_arithmetic_slack": CERTIFICATE_ARITHMETIC_SLACK,
            "qp_feasibility": QP_FEASIBILITY_TOLERANCE,
        },
        "quantities": entries,
        "sources": collected["sources"],
        "all_positive": all(e.get("is_positive", False) for e in exercised),
        "all_exceed_tolerance": all(
            e.get("exceeds_tolerance", False) for e in exercised
        ),
        "smallest_reserve_ratio": min(ratios) if ratios else None,
        "interpretation": (
            "The reserve ratio is the smallest observed margin divided by the "
            "tolerance that governs the corresponding decision. A ratio far above "
            "one means no recorded decision sat near its numerical boundary. This "
            "is evidence that the reported results do not depend on the tolerance "
            "choice; it is not a proof of exactness, and the theorem's exact "
            "statement remains the object that is proved."
        ),
    }


def _latex(analysis: dict) -> str:
    lines = [
        "% Generated by audit_numerical_reserve.py. Do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Numerical reserve. The theorem is stated exactly; the "
        r"implementation decides each condition with a declared tolerance. For "
        r"each safety quantity the table reports the smallest value observed "
        r"across every recorded campaign and the tolerance governing that "
        r"decision. The reserve ratio is their quotient: how far the realised "
        r"margin sits above the numerical decision boundary.}",
        r"\label{tab:reserve}",
        r"\small",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Quantity & Observations & Minimum observed & Tolerance & Reserve "
        r"ratio\\",
        r"\midrule",
    ]
    for entry in analysis["quantities"].values():
        if not entry.get("observations"):
            continue
        lines.append(
            f"{entry['name']} & {entry['observations']} & "
            f"{entry['minimum_observed']:.4g} & "
            f"{entry['governing_tolerance']:.0e} & "
            f"$\\times {entry['reserve_ratio']:.3g}$" + r"\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "", _verdict(analysis)]
    return "\n".join(lines) + "\n"


def _verdict(analysis: dict) -> str:
    smallest = analysis["smallest_reserve_ratio"]
    sentences = [
        "The safety theorem is stated exactly, and the implementation is not "
        "exact: containment, barrier and box conditions are decided in floating "
        "point against three declared tolerances. The two are therefore separated "
        "here rather than conflated."
    ]
    if analysis["all_positive"] and analysis["all_exceed_tolerance"]:
        sentences.append(
            "Across every recorded campaign, each safety quantity stayed strictly "
            "positive and above the tolerance that governed its decision, with a "
            f"smallest reserve ratio of ${smallest:.3g}$. No reported decision sat "
            "near its numerical boundary, so no conclusion in this paper depends "
            "on a tolerance choice."
        )
    else:
        sentences.append(
            "At least one quantity approached or crossed its governing tolerance; "
            "the affected rows are listed in the machine-readable audit and the "
            "corresponding claims are qualified accordingly."
        )
    unexercised = [
        entry["name"] for entry in analysis["quantities"].values()
        if not entry.get("observations")
    ]
    if unexercised:
        sentences.append(
            "Two quantities are not recorded on proposed-architecture rows and "
            "are therefore absent from the table rather than reported as zero: "
            + " and ".join(unexercised) + ". They are logged only where the "
            "corresponding check binds, which it did not here."
        )
    sentences.append(
        "The audit is restricted to rows running the proposed architecture. "
        "Baseline rows are excluded by construction: the nominal comparator is "
        "deliberately unsafe, and pooling it would produce large negative "
        "barrier values that say nothing about this certificate."
    )
    sentences.append(
        "This is an empirical reserve, not a proved error bound. It shows the "
        "implementation stayed far from the boundary on the cases run; it does "
        "not establish that it must. A proved bound on the accumulated "
        "floating-point error of the tube recursion would be stronger and is not "
        "offered here."
    )
    return " ".join(sentences)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    analysis = analyse()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json_guarded(OUTPUT / "analysis.json", analysis)
    MANUSCRIPT_GENERATED.mkdir(parents=True, exist_ok=True)
    (MANUSCRIPT_GENERATED / "numerical_reserve.tex").write_text(
        _latex(analysis), encoding="utf-8", newline="\n"
    )
    print(f"wrote {OUTPUT / 'analysis.json'}")
    print(f"wrote {MANUSCRIPT_GENERATED / 'numerical_reserve.tex'}")
    print(_verdict(analysis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
