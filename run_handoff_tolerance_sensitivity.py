"""Handoff state/action alignment audit and predefined tolerance sensitivity.

Answers the reviewer question in Analysis.pdf §4.12D:

1. what the tolerance actually is, and whether it is absolute or componentwise;
2. whether the theorem's exact-identity requirement is met by the code;
3. how large the observed misalignment really is;
4. whether tolerances of 1e-6 ... 1e-15 change acceptance;
5. what a tolerated misalignment would cost in safety and slew margin.

Point 5 is measured, not assumed: the handed-over state and command are
perturbed by a controlled amount and the replacement is re-certified, so the
margin change is read off the real certificate rather than bounded by hand.

Usage
-----
    python run_handoff_tolerance_sensitivity.py --validate
    python run_handoff_tolerance_sensitivity.py --execute
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from ma_revision.campaign import (  # noqa: E402
    CaseSpec,
    bounds_from,
    generate_and_preflight,
    load_runtime,
    route_generation_summary,
)
from ma_revision.handoff_tolerance import (  # noqa: E402
    CERTIFICATE_ARITHMETIC_SLACK,
    IMPLEMENTED_ALIGNMENT_ATOL,
    PERTURBATION_SWEEP,
    TOLERANCE_SWEEP,
    acceptance_table,
    alignment_residual,
    certificate_margins,
    margin_delta,
)
from ma_revision.provenance import (  # noqa: E402
    assert_seed_in_tier,
    campaign_directory,
    provenance_stamp,
    write_json_guarded,
)

CAMPAIGN = "handoff_tolerance_v1"
TIER = "sensitivity"
SEED_DOMAIN = "sensitivity"

UNCERTAINTY = {
    "position_error_inf_m": 0.005,
    "velocity_error_inf_mps": 0.01,
    "process_acceleration_inf_mps2": 0.03,
    "sample_period_seconds": 0.02,
}
CONTROLLER = {
    "mission_prefix_steps": 25,
    "handoff_lead_steps": 25,
    "expansion_quota_per_sample": 16,
    "terminal_guidance_slack_m": 0.02,
    "route_center_clearance_m": 0.25,
    "terminal_construction_slack_m": 0.02,
    "braking_gain": 3.0,
}
#: Predefined cases, fixed before execution. Two team sizes and both families.
CASES = (
    CaseSpec("s_n2_crossing_75000", 2, "crossing", 75000, 75500, 35.0),
    CaseSpec("s_n2_obstacle_75001", 2, "terminal_admissible_obstacle", 75001, 75501, 35.0),
    CaseSpec("s_n4_intersection_75002", 4, "rrs_intersection", 75002, 75502, 50.0),
    CaseSpec("s_n4_obstacle_75003", 4, "obstacle", 75003, 75503, 50.0),
    CaseSpec("s_n6_intersection_75004", 6, "radial_intersection", 75004, 75504, 75.0),
    CaseSpec("s_n6_obstacle_75005", 6, "radial_obstacle", 75005, 75505, 75.0),
)
#: Handoff lead values probed per case, fixed before execution.
HANDOFF_STEPS = (10, 25, 40)


def _startup_plan(runtime, scenario, params, bounds):
    from ma_isrl.wp2_backup_plan import (
        build_coordinated_backup_plan,
        build_finite_horizon_backup_plan,
    )

    measured = np.hstack([scenario.initial_positions, scenario.initial_velocities])
    previous = np.zeros((scenario.agent_count, 3))
    stopping = build_finite_horizon_backup_plan(
        measured, previous, scenario, params, bounds, maximum_steps=300
    )
    if not stopping.valid:
        return None, f"stopping plan invalid: {stopping.reason}"
    from ma_isrl.multi_uav import coordinated_route_cohorts

    cohorts = coordinated_route_cohorts(scenario)
    active = np.zeros(scenario.agent_count, dtype=bool)
    active[list(cohorts[0])] = True
    targets = np.array(
        [
            scenario.waypoints[agent][0]
            if scenario.waypoints[agent]
            else scenario.goal_positions[agent]
            for agent in range(scenario.agent_count)
        ]
    )
    plan = build_coordinated_backup_plan(
        measured,
        previous,
        stopping.action(0, measured),
        targets,
        active,
        scenario,
        params,
        bounds,
        mission_prefix_steps=CONTROLLER["mission_prefix_steps"],
        maximum_steps=300,
        braking_gain=CONTROLLER["braking_gain"],
        terminal_guidance_slack=CONTROLLER["terminal_guidance_slack_m"],
    )
    if not plan.valid:
        return None, f"coordinated startup plan invalid: {plan.reason}"
    return (plan, targets, active), ""


def _perturbed_replacement(source, step, targets, active, scenario, params, bounds, delta):
    """Rebuild the replacement from a perturbed handed-over state and command."""

    from ma_isrl.wp2_backup_plan import build_coordinated_backup_plan

    state = source.center_states[step].copy()
    action = source.nominal_actions[step].copy()
    if delta != 0.0:
        state[:, :3] += delta
        action += delta
    return build_coordinated_backup_plan(
        state,
        source.nominal_actions[step - 1],
        action,
        targets,
        active,
        scenario,
        params,
        bounds,
        mission_prefix_steps=CONTROLLER["mission_prefix_steps"],
        maximum_steps=300,
        braking_gain=CONTROLLER["braking_gain"],
        terminal_guidance_slack=CONTROLLER["terminal_guidance_slack_m"],
        initial_tube_p_radii=source.tube_p_radii[step],
        fixed_first_nominal_actions=action,
        certified_first_slew_clearance=max(0.0, source.minimum_slew_clearance),
    )


def validate() -> dict:
    for case in CASES:
        assert_seed_in_tier(case.scenario_seed, SEED_DOMAIN, kind="scenario")
        assert_seed_in_tier(case.noise_seed, SEED_DOMAIN, kind="noise")
    return {
        "protocol": "wp2_handoff_tolerance_sensitivity_v1",
        "implemented_alignment_atol": IMPLEMENTED_ALIGNMENT_ATOL,
        "certificate_arithmetic_slack": CERTIFICATE_ARITHMETIC_SLACK,
        "tolerance_sweep": list(TOLERANCE_SWEEP),
        "perturbation_sweep": list(PERTURBATION_SWEEP),
        "handoff_steps": list(HANDOFF_STEPS),
        "cases": [case.as_dict() for case in CASES],
        "specification": {
            "kind": "absolute componentwise (numpy.allclose with rtol=0.0)",
            "applies_to": [
                "first tube centre state",
                "first tube P-radii",
                "first nominal command",
            ],
            "code_reference": "wp2_backup_plan.py:144 CertifiedBackupHandoff.valid",
            "manuscript_value_reported": 1e-10,
            "code_value": IMPLEMENTED_ALIGNMENT_ATOL,
            "discrepancy": (
                "The manuscript reports 1e-10 for the handoff command match; the "
                "code uses 1e-12 for alignment and 1e-10 as the separate "
                "certificate arithmetic slack. The manuscript text must be "
                "corrected to distinguish the two."
            ),
            "theorem_requirement": (
                "The theorem assumes exact identity of the handed-over state and "
                "command. The implementation's tolerance only makes the "
                "floating-point comparison well posed."
            ),
            "included_in_slew_reserve": (
                "No. The inherited slew clearance is passed through as "
                "certified_first_slew_clearance and is not reduced by the "
                "alignment tolerance; the tolerance is a comparison threshold, "
                "not a reserved margin."
            ),
        },
        "tuning_policy": (
            "The sweep and the case list are fixed before execution and are not "
            "adjusted afterwards. The tolerance is not tuned on the protected or "
            "replication sets."
        ),
    }


def execute(output: Path) -> dict:
    runtime = load_runtime()
    bounds = bounds_from(runtime, UNCERTAINTY)
    from ma_isrl.wp2_backup_plan import build_aligned_coordinated_handoff

    records = []
    residuals = []
    handoff_rows = []
    perturbation_rows = []

    for case in CASES:
        record, scenario, params = generate_and_preflight(
            runtime,
            case,
            bounds,
            route_center_clearance=CONTROLLER["route_center_clearance_m"],
            terminal_construction_slack=CONTROLLER["terminal_construction_slack_m"],
        )
        records.append(record)
        if not record.admitted:
            print(f"{case.case_id}: not admitted ({record.rejection_reason})")
            continue
        built, error = _startup_plan(runtime, scenario, params, bounds)
        if built is None:
            print(f"{case.case_id}: {error}")
            handoff_rows.append({"case_id": case.case_id, "error": error})
            continue
        source, targets, active = built

        for step in HANDOFF_STEPS:
            if not 1 <= step < source.horizon_steps:
                continue
            handoff = build_aligned_coordinated_handoff(
                source,
                step,
                targets,
                active,
                scenario,
                params,
                bounds,
                mission_prefix_steps=CONTROLLER["mission_prefix_steps"],
                maximum_steps=300,
                braking_gain=CONTROLLER["braking_gain"],
                terminal_guidance_slack=CONTROLLER["terminal_guidance_slack_m"],
            )
            residual = alignment_residual(handoff)
            residuals.append(residual)
            nominal_margins = certificate_margins(handoff.replacement_plan)
            handoff_rows.append(
                {
                    "case_id": case.case_id,
                    "agents": case.agents,
                    "handoff_step": step,
                    "source_horizon": source.horizon_steps,
                    "handoff_valid": bool(handoff.valid),
                    "residual": residual.as_dict(),
                    "accepted_at_implemented_atol": residual.accepted_at(
                        IMPLEMENTED_ALIGNMENT_ATOL
                    ),
                    "exactly_aligned": residual.worst == 0.0,
                    "certificate_margins": nominal_margins,
                }
            )
            print(
                f"{case.case_id} step {step}: residual={residual.worst:.3e} "
                f"valid={handoff.valid}"
            )

            for delta in PERTURBATION_SWEEP:
                perturbed = _perturbed_replacement(
                    source, step, targets, active, scenario, params, bounds, delta
                )
                row = {
                    "case_id": case.case_id,
                    "agents": case.agents,
                    "handoff_step": step,
                    "perturbation_m_and_mps2": delta,
                    "replacement_valid": bool(perturbed.valid),
                    "replacement_reason": perturbed.reason,
                    "accepted_at_atol": {
                        f"{atol:g}": bool(delta <= atol) for atol in TOLERANCE_SWEEP
                    },
                }
                if perturbed.valid and nominal_margins["valid"]:
                    row["margin_delta"] = margin_delta(
                        certificate_margins(perturbed), nominal_margins
                    )
                perturbation_rows.append(row)

    summary = {
        "protocol": "wp2_handoff_tolerance_sensitivity_v1",
        "provenance": provenance_stamp(
            tier=TIER,
            campaign=CAMPAIGN,
            configuration={"controller": CONTROLLER, "uncertainty": UNCERTAINTY},
            seed_domain=SEED_DOMAIN,
            notes="Predefined handoff-tolerance audit and sensitivity sweep.",
        ),
        "specification": validate()["specification"],
        "route_generation_summary": route_generation_summary(records),
        "handoffs": handoff_rows,
        "acceptance_by_tolerance": acceptance_table(residuals),
        "perturbation_sensitivity": perturbation_rows,
        "observed": {
            "handoffs_constructed": len(residuals),
            "worst_observed_residual": (
                max((residual.worst for residual in residuals), default=float("nan"))
            ),
            "exactly_aligned_fraction": (
                sum(1 for residual in residuals if residual.worst == 0.0) / len(residuals)
                if residuals
                else float("nan")
            ),
        },
    }
    write_json_guarded(output / "summary.json", summary)
    return summary


def _report(summary: dict) -> str:
    lines = ["# Handoff state/action alignment tolerance\n"]
    specification = summary["specification"]
    lines.append("## Specification\n")
    lines.append("| Property | Value |")
    lines.append("| -------- | ----- |")
    lines.append(f"| Kind | {specification['kind']} |")
    lines.append(f"| Code value | {specification['code_value']:g} |")
    lines.append(f"| Manuscript value | {specification['manuscript_value_reported']:g} |")
    lines.append(f"| Applies to | {', '.join(specification['applies_to'])} |")
    lines.append(f"| Code reference | `{specification['code_reference']}` |")
    lines.append(f"\n**Discrepancy.** {specification['discrepancy']}\n")
    lines.append(f"**Theorem.** {specification['theorem_requirement']}\n")
    lines.append(f"**Slew reserve.** {specification['included_in_slew_reserve']}\n")

    observed = summary["observed"]
    lines.append("\n## Observed alignment\n")
    lines.append(f"- Handoffs constructed: {observed['handoffs_constructed']}")
    lines.append(f"- Worst observed misalignment: {observed['worst_observed_residual']:.3e}")
    lines.append(
        f"- Exactly aligned fraction: {observed['exactly_aligned_fraction']:.4f}"
    )

    lines.append("\n## Acceptance across the predefined tolerance sweep\n")
    lines.append("| Alignment atol | Accepted | Rejected | False-rejection indicator |")
    lines.append("| ---- | ---- | ---- | ---- |")
    for row in summary["acceptance_by_tolerance"]:
        lines.append(
            f"| {row['alignment_atol']:g} | {row['accepted']} | {row['rejected']} | "
            f"{row['false_rejection_indicator']} |"
        )

    lines.append("\n## Perturbed-handoff sensitivity\n")
    lines.append(
        "A perturbation of size delta is injected into the handed-over position "
        "and command, and the replacement is re-certified. This measures what a "
        "looser tolerance would actually cost.\n"
    )
    lines.append(
        "| delta | replacements | valid | worst pairwise margin change (m) | worst slew margin change (m/s^2) |"
    )
    lines.append("| ---- | ---- | ---- | ---- | ---- |")
    by_delta: dict[float, list[dict]] = {}
    for row in summary["perturbation_sensitivity"]:
        by_delta.setdefault(row["perturbation_m_and_mps2"], []).append(row)
    for delta in sorted(by_delta):
        rows = by_delta[delta]
        valid = sum(1 for row in rows if row["replacement_valid"])
        pair_changes = [
            row["margin_delta"]["minimum_pairwise_clearance_m"]
            for row in rows
            if "margin_delta" in row
        ]
        slew_changes = [
            row["margin_delta"]["minimum_slew_clearance_mps2"]
            for row in rows
            if "margin_delta" in row
        ]
        worst_pair = min(pair_changes) if pair_changes else float("nan")
        worst_slew = min(slew_changes) if slew_changes else float("nan")
        lines.append(
            f"| {delta:g} | {len(rows)} | {valid} | {worst_pair:+.3e} | {worst_slew:+.3e} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--execute", action="store_true")
    arguments = parser.parse_args(argv)

    validation = validate()
    output = campaign_directory(TIER, CAMPAIGN)
    if arguments.validate or not arguments.execute:
        write_json_guarded(output / "validation.json", validation)
        print(json.dumps(validation["specification"], indent=2))
        return 0

    summary = execute(output)
    (output / "tolerance_report.md").write_text(
        _report(summary), encoding="utf-8", newline="\n"
    )
    print(f"wrote {output / 'summary.json'}")
    print(f"wrote {output / 'tolerance_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
