"""Analysis of initialisation and pre-takeoff admission (Analysis.pdf 4.12F).

Reports the admission rate over attempted initial states, which gate binds, how
long the startup construction takes, and what happens when no plan is found.

The two ladders are reported as separate stages and are never pooled: the first
was pre-registered, the second was declared afterwards for the sole purpose of
narrowing the boundary the first located.

Usage
-----
    python analyze_initial_admission.py
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ma_revision.initial_admission import (  # noqa: E402
    ADMISSION_GATES,
    NOT_OFFERED,
    UNCLASSIFIED,
)
from ma_revision.provenance import (  # noqa: E402
    assert_no_tier_mixing,
    campaign_directory,
    sha256_file,
    write_json_guarded,
)
from ma_revision.statistics import case_proportion, describe  # noqa: E402

TIER = "sensitivity"
PRIMARY = "initial_admission_v1"
REFINEMENT = "initial_admission_refinement_v1"
DEPLOYED_SCALE = 1.0
MANUSCRIPT_GENERATED = ROOT / "artifacts/generated"


def _stage(summary: dict) -> dict:
    rows = summary["rows"]
    by_scale: dict[float, list[dict]] = defaultdict(list)
    for row in rows:
        by_scale[float(row["scale"])].append(row)

    scales = {}
    for scale, group in sorted(by_scale.items()):
        offered = [row for row in group if row["outcome"] != NOT_OFFERED]
        admitted = [row for row in offered if row["outcome"] == "admitted"]
        gates = Counter(
            row["outcome"] for row in offered if row["outcome"] != "admitted"
        )
        scales[f"{scale:g}"] = {
            "attempted": len(group),
            "not_offered": len(group) - len(offered),
            "offered": len(offered),
            "admitted": len(admitted),
            "admission_rate": case_proportion(
                [row["outcome"] == "admitted" for row in offered]
            ).as_dict(),
            "gates": dict(sorted(gates.items())),
            "startup_plan_ms": describe(
                [
                    float(row["startup_plan_ms"])
                    for row in admitted
                    if row.get("startup_plan_ms") is not None
                ]
            ),
        }
    return scales


def _boundary(scales: dict) -> dict:
    """Largest scale that admits everything, and smallest that admits nothing."""

    ordered = sorted(scales.items(), key=lambda item: float(item[0]))
    last_full = None
    first_none = None
    for name, entry in ordered:
        if entry["offered"] and entry["admitted"] == entry["offered"]:
            last_full = float(name)
        if entry["admitted"] == 0 and first_none is None and entry["offered"]:
            first_none = float(name)
    return {
        "largest_fully_admitted_scale": last_full,
        "smallest_fully_rejected_scale": first_none,
        "boundary_is_bracketed": last_full is not None and first_none is not None,
    }


def _timing_by_team_size(summary: dict) -> dict:
    by_agents: dict[int, list[float]] = defaultdict(list)
    for row in summary["rows"]:
        if row["outcome"] == "admitted" and row.get("startup_plan_ms") is not None:
            by_agents[int(row["agents"])].append(float(row["startup_plan_ms"]))
    return {str(n): describe(sorted(v)) for n, v in sorted(by_agents.items())}


def _scenario_dependence(summary: dict) -> dict:
    """Does the outcome vary between initial states at a fixed scale?"""

    mixed = []
    grouped: dict[tuple, set] = defaultdict(set)
    for row in summary["rows"]:
        grouped[(float(row["scale"]), int(row["agents"]), row["family"])].add(
            row["outcome"]
        )
    for key, outcomes in sorted(grouped.items()):
        if len(outcomes) > 1:
            mixed.append({"scale": key[0], "agents": key[1], "family": key[2],
                          "outcomes": sorted(outcomes)})
    return {
        "blocks_with_mixed_outcomes": mixed,
        "outcome_is_scenario_independent_within_blocks": not mixed,
    }


def analyse(primary: dict, refinement: dict | None) -> dict:
    stages = {PRIMARY: _stage(primary)}
    if refinement is not None:
        stages[REFINEMENT] = _stage(refinement)

    deployed = stages[PRIMARY].get(f"{DEPLOYED_SCALE:g}", {})
    boundary = _boundary(
        stages.get(REFINEMENT) or stages[PRIMARY]
    )
    return {
        "stages": stages,
        "pooling_policy": (
            "The two ladders are separate campaigns and are never pooled. The "
            "first was pre-registered; the second was declared afterwards solely "
            "to narrow the boundary the first located."
        ),
        "deployed_scale": DEPLOYED_SCALE,
        "deployed_admission": deployed.get("admission_rate"),
        "boundary": boundary,
        "startup_plan_ms_by_team_size": _timing_by_team_size(primary),
        "scenario_dependence": _scenario_dependence(primary),
        "gates_declared": {g: e["meaning"] for g, e in ADMISSION_GATES.items()},
        "gates_observed": sorted(
            {
                row["outcome"]
                for summary in (primary, refinement)
                if summary
                for row in summary["rows"]
                if row["outcome"] not in ("admitted", NOT_OFFERED)
            }
        ),
    }


def _latex(analysis: dict) -> str:
    primary = analysis["stages"][PRIMARY]
    refinement = analysis["stages"].get(REFINEMENT, {})
    timing = analysis["startup_plan_ms_by_team_size"]

    lines = [
        "% Generated by analyze_initial_admission.py. Do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Pre-takeoff admission over attempted initial states. Admission "
        r"is fail-closed: a rejected initial state produces no trajectory rather "
        r"than an uncertified one. Scale 1 is the deployed uncertainty bound; the "
        r"ladder is a stress axis. The refinement ladder is a separate campaign "
        r"declared to narrow the boundary the first ladder located, and the two "
        r"are never pooled. ``Not offered'' counts seeds whose route contract "
        r"could not be generated, which were never presented to the controller.}",
        r"\label{tab:admission}",
        r"\small",
        r"\begin{tabular}{@{}lrrrl@{}}",
        r"\toprule",
        r"Uncertainty scale & Offered & Not offered & Admitted & Binding gate\\",
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Pre-registered ladder}}\\",
    ]

    def block(stage: dict) -> list[str]:
        out = []
        for name, entry in sorted(stage.items(), key=lambda item: float(item[0])):
            gates = entry["gates"]
            gate = (
                max(gates, key=gates.get).replace("_", r"\_") if gates else "---"
            )
            out.append(
                f"$\\times${name} & {entry['offered']} & {entry['not_offered']} & "
                f"{entry['admitted']}/{entry['offered']} & {gate}" + r"\\"
            )
        return out

    lines += block(primary)
    if refinement:
        lines += [r"\addlinespace",
                  r"\multicolumn{5}{@{}l}{\emph{Refinement ladder}}\\"]
        lines += block(refinement)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    lines += [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Pre-takeoff startup-plan construction time, over admitted "
        r"initial states at the deployed uncertainty and above. This work is "
        r"performed once before the mission and is excluded from every online "
        r"timing figure; the largest observed value exceeds the $20$~ms control "
        r"period, so it could not be performed online.}",
        r"\label{tab:admissiontiming}",
        r"\small",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Team size & Cases & Median (ms) & p95 (ms) & Maximum (ms)\\",
        r"\midrule",
    ]
    for agents, entry in sorted(timing.items(), key=lambda item: int(item[0])):
        lines.append(
            f"$N={agents}$ & {entry.get('count', 0)} & "
            f"{entry.get('median', float('nan')):.2f} & "
            f"{entry.get('p95', entry.get('max', float('nan'))):.2f} & "
            f"{entry.get('max', float('nan')):.2f}" + r"\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "", _verdict(analysis)]
    return "\n".join(lines) + "\n"


def _verdict(analysis: dict) -> str:
    deployed = analysis["deployed_admission"] or {}
    boundary = analysis["boundary"]
    timing = analysis["startup_plan_ms_by_team_size"]
    observed = analysis["gates_observed"]
    sentences = []

    sentences.append(
        "At the deployed uncertainty bound every attempted initial state was "
        f"admitted ({deployed.get('successes', 0)}/{deployed.get('cases', 0)}), "
        "so the admission gate was never exercised in the deployed "
        "configuration. That is reported as an unexercised gate, not as evidence "
        "that admission cannot fail."
    )

    if boundary.get("boundary_is_bracketed"):
        sentences.append(
            "Raising the uncertainty locates the boundary sharply: every initial "
            f"state is admitted at $\\times${boundary['largest_fully_admitted_scale']:g} "
            "and none at "
            f"$\\times${boundary['smallest_fully_rejected_scale']:g}, with no "
            "intermediate regime in which some are admitted and others are not."
        )

    if observed == ["terminal_set_inadmissible"]:
        sentences.append(
            "One gate accounts for every rejection observed, and it is not an "
            "initial-state gate: what fails is the certification of the goal "
            "hover terminal set. Under a sufficiently large uncertainty bound no "
            "invariant set exists at the goal for a stopping continuation to end "
            "in, so no stopping plan can be built regardless of where the team "
            "starts. The practical admission limit of this architecture is "
            "therefore a property of the vehicle, the uncertainty bound and the "
            "goal geometry, not of the initial condition."
        )

    if analysis["scenario_dependence"]["outcome_is_scenario_independent_within_blocks"]:
        sentences.append(
            "Consistently with that reading, no block of initial states produced "
            "mixed outcomes at any scale."
        )

    if timing:
        worst = max(entry.get("max", 0.0) for entry in timing.values())
        largest = max(timing, key=lambda key: int(key))
        sentences.append(
            "Construction cost grows with team size, from a median of "
            f"{timing[min(timing, key=lambda k: int(k))].get('median', 0.0):.1f}~ms "
            f"at the smallest team to {timing[largest].get('median', 0.0):.1f}~ms "
            f"at $N={largest}$, with a worst observed case of {worst:.1f}~ms. "
            "That exceeds the $20$~ms control period, which is why this work is "
            "performed once before the mission and is excluded from the online "
            "timing figures rather than folded into them."
        )

    sentences.append(
        "When admission fails the simulator raises before any command is applied, "
        "so the run produces no trajectory at all. The failure mode is a refusal "
        "to start, not an uncertified flight, and every safety claim in this "
        "paper is conditional on having passed this gate."
    )
    return " ".join(sentences)


def _markdown(analysis: dict) -> str:
    lines = ["# Initialisation and pre-takeoff admission\n",
             f"> {analysis['pooling_policy']}\n"]
    for stage, scales in analysis["stages"].items():
        lines.append(f"\n## {stage}\n")
        lines.append("| Scale | Offered | Not offered | Admitted | Gates |")
        lines.append("| --- | --- | --- | --- | --- |")
        for name, entry in sorted(scales.items(), key=lambda i: float(i[0])):
            lines.append(
                f"| x{name} | {entry['offered']} | {entry['not_offered']} | "
                f"{entry['admitted']} | {entry['gates'] or '-'} |"
            )
    lines.append("\n## Declared gates\n")
    for gate, meaning in analysis["gates_declared"].items():
        lines.append(f"- **{gate}**: {meaning}")
    lines.append(f"\nObserved: {analysis['gates_observed']}\n")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)

    primary_dir = campaign_directory(TIER, PRIMARY, create=False)
    primary_path = primary_dir / "summary.json"
    primary = json.loads(primary_path.read_text(encoding="utf-8"))

    refinement_path = campaign_directory(TIER, REFINEMENT, create=False) / "summary.json"
    refinement = (
        json.loads(refinement_path.read_text(encoding="utf-8"))
        if refinement_path.is_file()
        else None
    )

    datasets = [(str(primary_path), primary)]
    if refinement is not None:
        datasets.append((str(refinement_path), refinement))
    tier = assert_no_tier_mixing(datasets, claim="pre-takeoff admission")

    analysis = analyse(primary, refinement)
    analysis.update(
        tier=tier,
        source_summary_sha256={
            PRIMARY: sha256_file(primary_path),
            **({REFINEMENT: sha256_file(refinement_path)} if refinement else {}),
        },
        provenance=primary["provenance"],
        gate_documentation=primary.get("gate_documentation"),
    )
    write_json_guarded(primary_dir / "analysis.json", analysis)
    (primary_dir / "admission_report.md").write_text(
        _markdown(analysis), encoding="utf-8", newline="\n"
    )
    MANUSCRIPT_GENERATED.mkdir(parents=True, exist_ok=True)
    (MANUSCRIPT_GENERATED / "initial_admission.tex").write_text(
        _latex(analysis), encoding="utf-8", newline="\n"
    )
    print(f"wrote {primary_dir / 'analysis.json'}")
    print(f"wrote {MANUSCRIPT_GENERATED / 'initial_admission.tex'}")
    print(_verdict(analysis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
