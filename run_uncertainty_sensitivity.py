"""Uncertainty-magnitude and worst-case-realisation sensitivity.

Scope, and why it is what it is
-------------------------------
The frozen simulator refuses any injected uncertainty that exceeds the
certificate bounds (``multi_uav.py:2988``, ``:3040``, ``:3054``), and it exposes
no injection point for observation delay, command delay, actuator lag, or a
plant/planner model mismatch. Those perturbations therefore cannot be produced
through the public interface, and ``src/ma_isrl`` is frozen because the
protected campaign binds its implementation identity to the hash of that
directory. Those studies are recorded as blocked in
``REVISION_IMPLEMENTATION_STATUS.md``, with the exact change that would unblock
them, rather than approximated by something that is not a delay.

What this campaign does measure, inside the certified envelope:

1. **Uncertainty magnitude.** Bounds and injected noise are scaled together over
   a predefined sweep, so the certificate is re-derived at each scale. This
   quantifies the conservatism-versus-completion trade-off.
2. **Disturbance realisation.** At a fixed magnitude, the random realisation is
   replaced by predefined worst-case patterns rather than uniform sampling: a
   constant bias at the bound, a per-sample alternating pattern at the bound
   (maximum realisation rate), and a converging pattern that drives every
   vehicle toward the team centroid while biasing its measured position away
   from it, so the controller systematically under-reacts to closing geometry.

These are empirical robustness tests. The formal guarantee covers the declared
bounded-uncertainty set with an arbitrary realisation inside it; the realisation
patterns below probe whether the implementation attains that worst case, not
whether the theorem extends anywhere.

Usage
-----
    python run_uncertainty_sensitivity.py --validate
    python run_uncertainty_sensitivity.py --execute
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
    noise_from,
    route_generation_summary,
    run_row,
)
from ma_revision.planning_modes import arm_definitions  # noqa: E402
from ma_revision.provenance import (  # noqa: E402
    assert_seed_in_tier,
    campaign_directory,
    provenance_stamp,
    write_json_guarded,
)

CAMPAIGN = "uncertainty_sensitivity_v1"
TIER = "sensitivity"
SEED_DOMAIN = "sensitivity"

#: Predefined magnitude sweep. Bounds and injected noise scale together.
SCALES = (0.5, 1.0, 1.5, 2.0)

#: Predefined realisation patterns, fixed before execution.
REALISATIONS = ("uniform", "bound_constant", "bound_alternating", "bound_converging")

BASE_UNCERTAINTY = {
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
    "hocbf_robust_margin": 0.01,
}
CASES = (
    CaseSpec("u_n2_crossing_75100", 2, "crossing", 75100, 75600, 35.0),
    CaseSpec("u_n2_obstacle_75101", 2, "terminal_admissible_obstacle", 75101, 75601, 35.0),
    CaseSpec("u_n4_intersection_75102", 4, "rrs_intersection", 75102, 75602, 50.0),
    CaseSpec("u_n4_obstacle_75103", 4, "obstacle", 75103, 75603, 50.0),
    CaseSpec("u_n6_intersection_75104", 6, "radial_intersection", 75104, 75604, 60.0),
    CaseSpec("u_n8_obstacle_75105", 8, "radial_obstacle", 75105, 75605, 60.0),
)

#: Safety factor keeping an at-the-bound realisation strictly inside the
#: simulator's validation tolerance, so a construction is never rejected for a
#: last-bit rounding excess rather than for a scientific reason.
BOUND_FRACTION = 1.0 - 1e-9


def _sequences(
    pattern: str,
    scenario,
    steps: int,
    uncertainty: dict[str, float],
    scale: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Build the predefined measurement-error and process-acceleration sequences."""

    count = scenario.agent_count
    position_bound = scale * uncertainty["position_error_inf_m"] * BOUND_FRACTION
    velocity_bound = scale * uncertainty["velocity_error_inf_mps"] * BOUND_FRACTION
    process_bound = scale * uncertainty["process_acceleration_inf_mps2"] * BOUND_FRACTION

    if pattern == "uniform":
        return None, None  # the simulator draws its own realisation

    measurement = np.zeros((steps, count, 6))
    process = np.zeros((steps, count, 3))

    if pattern == "bound_constant":
        measurement[:, :, :3] = position_bound
        measurement[:, :, 3:] = velocity_bound
        process[:] = process_bound
        return measurement, process

    if pattern == "bound_alternating":
        sign = np.where(np.arange(steps) % 2 == 0, 1.0, -1.0)[:, None, None]
        measurement[:, :, :3] = sign * position_bound
        measurement[:, :, 3:] = sign * velocity_bound
        process[:] = sign * process_bound
        return measurement, process

    if pattern == "bound_converging":
        # Fixed a priori from the initial geometry: push every vehicle toward the
        # team centroid (worst case for separation) and bias its measured
        # position away from the centroid, so the controller sees more clearance
        # than exists.
        centroid = scenario.initial_positions.mean(axis=0)
        offset = scenario.initial_positions - centroid
        norms = np.linalg.norm(offset, axis=1, keepdims=True)
        direction = np.divide(
            offset, norms, out=np.zeros_like(offset), where=norms > 1e-9
        )
        process[:] = -process_bound * direction[None, :, :]
        measurement[:, :, :3] = position_bound * direction[None, :, :]
        measurement[:, :, 3:] = -velocity_bound * direction[None, :, :]
        return measurement, process

    raise ValueError(f"unknown realisation pattern {pattern!r}")


def validate() -> dict:
    for case in CASES:
        assert_seed_in_tier(case.scenario_seed, SEED_DOMAIN, kind="scenario")
        assert_seed_in_tier(case.noise_seed, SEED_DOMAIN, kind="noise")
    return {
        "protocol": "wp2_uncertainty_sensitivity_v1",
        "scales": list(SCALES),
        "realisations": list(REALISATIONS),
        "cases": [case.as_dict() for case in CASES],
        "base_uncertainty": BASE_UNCERTAINTY,
        "excluded_and_why": {
            "observation_delay": (
                "No injection point: the simulator forms the measurement as true "
                "state plus a bounded additive sequence, and a d-sample delay is "
                "a trajectory-dependent transformation, not an additive sequence."
            ),
            "command_delay_and_actuator_lag": (
                "No injection point: the applied command is integrated directly; "
                "a lag would have to be inserted inside the frozen execution loop."
            ),
            "disturbance_bound_mismatch": (
                "Refused by construction: multi_uav.py:2988 rejects any declared "
                "or injected uncertainty exceeding the certificate bounds, which "
                "is the correct behaviour for the certificate but forecloses a "
                "bound-mismatch study through the public interface."
            ),
            "plant_planner_model_mismatch": (
                "Not separable: the same UAVParams object supplies both the "
                "simulated plant and the certificate, so the two cannot be "
                "given different drag, effectiveness or wind values."
            ),
            "unblocking_change": (
                "Each of the above needs a new keyword argument inside "
                "simulate_multi_uav. That file is frozen because the protected "
                "campaign binds its implementation identity to the SHA-256 of "
                "src/ma_isrl/*.py. Unblocking requires snapshotting the "
                "protected-era package, repointing the protected validators at "
                "the snapshot, and then extending the live simulator "
                "(requires-author-review)."
            ),
        },
        "interpretation": (
            "Empirical robustness inside the declared uncertainty set. This is "
            "sensitivity under worst-case realisations, not a delay-robustness "
            "or mismatch-robustness guarantee."
        ),
    }


def execute(output: Path) -> dict:
    runtime = load_runtime()
    arm = arm_definitions(CONTROLLER)["P_REFERENCE"]
    records = []
    rows: list[dict] = []

    for scale in SCALES:
        bounds = bounds_from(runtime, BASE_UNCERTAINTY, scale)
        noise = noise_from(runtime, BASE_UNCERTAINTY, scale)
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
                rows.append(
                    {
                        "case_id": case.case_id,
                        "agents": case.agents,
                        "uncertainty_scale": scale,
                        "realisation": None,
                        "admitted": False,
                        "rejection_reason": record.rejection_reason,
                    }
                )
                print(
                    f"scale {scale}: {case.case_id} not admitted "
                    f"({record.rejection_reason})",
                    flush=True,
                )
                continue

            steps = int(round(case.duration_seconds / 0.02))
            for pattern in REALISATIONS:
                rng = np.random.default_rng(case.noise_seed)
                measurement, process = _sequences(
                    pattern, scenario, steps, BASE_UNCERTAINTY, scale, rng
                )
                kwargs = dict(arm["simulate"])
                if measurement is not None:
                    kwargs["measurement_error_sequence"] = measurement
                    kwargs["process_acceleration_sequence"] = process
                row = run_row(
                    runtime,
                    case,
                    f"{pattern}@{scale}",
                    kwargs,
                    scenario=scenario,
                    params=params,
                    bounds=bounds,
                    noise=noise,
                    learning_kwargs=arm["learning"],
                    collect_attempts=False,
                )
                payload = row.as_dict()
                payload.update(
                    uncertainty_scale=scale, realisation=pattern, admitted=True
                )
                rows.append(payload)
                status = (
                    "EXCEPTION"
                    if row.exception
                    else (
                        "ok"
                        if row.extended["safe_plus_goal_completion"] == 1.0
                        else "incomplete"
                    )
                )
                print(
                    f"scale {scale} {pattern}: {case.case_id} {status}", flush=True
                )

    summary = {
        "protocol": "wp2_uncertainty_sensitivity_v1",
        "provenance": provenance_stamp(
            tier=TIER,
            campaign=CAMPAIGN,
            configuration={
                "controller": CONTROLLER,
                "uncertainty": BASE_UNCERTAINTY,
                "scales": list(SCALES),
                "realisations": list(REALISATIONS),
            },
            seed_domain=SEED_DOMAIN,
            notes="Uncertainty magnitude and worst-case realisation sensitivity.",
        ),
        "design": validate(),
        "route_generation_summary": route_generation_summary(records),
        "rows": rows,
    }
    write_json_guarded(output / "summary.json", summary)
    return summary


def _report(summary: dict) -> str:
    lines = ["# Uncertainty magnitude and realisation sensitivity\n"]
    lines.append(f"> {summary['design']['interpretation']}\n")
    lines.append("\n## Completion and safety by scale and realisation\n")
    lines.append(
        "| Scale | Realisation | executed | safe+goal | violations | fallback "
        "| deadlocks | lost continuation | exceptions |"
    )
    lines.append("| " + " --- |" * 9)
    for scale in summary["design"]["scales"]:
        for pattern in summary["design"]["realisations"]:
            rows = [
                row
                for row in summary["rows"]
                if row.get("uncertainty_scale") == scale
                and row.get("realisation") == pattern
            ]
            executed = [row for row in rows if row.get("extended")]
            if not rows:
                continue
            exceptions = sum(1 for row in rows if row.get("exception"))

            def count(key: str) -> int:
                return sum(
                    1
                    for row in executed
                    if row["extended"]["failure_categories"][key]
                )

            lines.append(
                f"| {scale} | {pattern} | {len(executed)} | "
                f"{sum(row['extended']['safe_plus_goal_completion'] for row in executed):.0f}"
                f"/{len(executed)} | {count('safety_violation')} | "
                f"{count('uncertified_fallback')} | {count('deadlock')} | "
                f"{count('lost_certified_continuation')} | {exceptions} |"
            )
    lines.append("\n## Not measured, and why\n")
    for key, reason in summary["design"]["excluded_and_why"].items():
        lines.append(f"- **{key}**: {reason}")
    return "\n".join(lines) + "\n"


def _latex(summary: dict) -> str:
    """Emit the RQ5 uncertainty table. Every number comes from the raw campaign."""

    design = summary["design"]
    lines = [
        "% Generated by run_uncertainty_sensitivity.py. Do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Uncertainty magnitude and disturbance-realisation sensitivity. "
        r"Bounds and injected disturbance are scaled together, so the certificate is "
        r"re-derived at each scale. \emph{uniform} draws a random realisation; the "
        r"remaining patterns hold the disturbance and estimator error at the bound, "
        r"with \emph{converging} driving every vehicle toward the team centroid while "
        r"biasing its measured position away from it. Empirical robustness inside the "
        r"declared uncertainty set, not a guarantee.}",
        r"\label{tab:uncertainty}",
        r"\small",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Scale & Realisation & Cases & Safe+goal & Violations & Fallback & Deadlocks\\",
        r"\midrule",
    ]
    for scale in design["scales"]:
        for pattern in design["realisations"]:
            rows = [
                row
                for row in summary["rows"]
                if row.get("uncertainty_scale") == scale
                and row.get("realisation") == pattern
            ]
            executed = [row for row in rows if row.get("extended")]
            if not executed:
                continue

            def count(key: str) -> int:
                return sum(
                    1 for row in executed if row["extended"]["failure_categories"][key]
                )

            complete = sum(
                row["extended"]["safe_plus_goal_completion"] for row in executed
            )
            lines.append(
                f"{scale} & {pattern.replace('_', chr(92) + '_')} & {len(executed)} & "
                f"{complete:.0f}/{len(executed)} & {count('safety_violation')} & "
                f"{count('uncertified_fallback')} & {count('deadlock')}"
                + r"\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    lines.append(_latex_verdict(summary))
    return "\n".join(lines) + "\n"


def _latex_verdict(summary: dict) -> str:
    """State what degraded and what did not, from the data."""

    executed = [row for row in summary["rows"] if row.get("extended")]
    if not executed:
        return "No case executed, so no sensitivity is reported."

    def flagged(row, key):
        return row["extended"]["failure_categories"][key]

    unsafe = [row for row in executed if flagged(row, "safety_violation")]
    fallback = [row for row in executed if flagged(row, "uncertified_fallback")]
    lost = [row for row in executed if flagged(row, "lost_certified_continuation")]
    deadlocked = [row for row in executed if flagged(row, "deadlock")]

    scales_complete = sorted(
        {
            row["uncertainty_scale"]
            for row in executed
            if all(
                other["extended"]["safe_plus_goal_completion"] == 1.0
                for other in executed
                if other["uncertainty_scale"] == row["uncertainty_scale"]
            )
        }
    )
    scales_degraded = sorted(
        {row["uncertainty_scale"] for row in executed}
    )
    scales_degraded = [s for s in scales_degraded if s not in scales_complete]

    parts = []
    if scales_complete:
        parts.append(
            "Every case completed safely at uncertainty scales "
            + ", ".join(f"${s}$" for s in scales_complete)
            + ", under all four realisation patterns including the adversarial "
            "converging one."
        )
    if scales_degraded:
        parts.append(
            "Completion degrades at scale "
            + ", ".join(f"${s}$" for s in scales_degraded)
            + ", where "
            f"{len(deadlocked)} of {len(executed)} cases deadlock."
        )
    if not unsafe and not fallback and not lost:
        parts.append(
            "Across every scale and realisation there is no true-state violation, no "
            "uncertified fallback and no loss of the certified continuation. What "
            "degrades as the declared uncertainty is inflated is liveness, not "
            "safety: the certificate becomes conservative enough that the teams stop "
            "rather than proceed."
        )
    else:
        parts.append(
            f"Safety-relevant failures were observed ({len(unsafe)} violations, "
            f"{len(fallback)} fallbacks, {len(lost)} continuation losses); these are "
            "retained and reported."
        )
    parts.append(
        "This is sensitivity under worst-case realisations inside the declared "
        "uncertainty set. Observation delay, command delay, actuator lag and "
        "plant/planner model mismatch are not measured here and are not claimed; the "
        "reasons are stated in the limitations."
    )
    return " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="regenerate the report and table from an existing summary.json",
    )
    arguments = parser.parse_args(argv)

    validation = validate()
    output = campaign_directory(TIER, CAMPAIGN)
    if arguments.report_only:
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    elif arguments.validate or not arguments.execute:
        write_json_guarded(output / "validation.json", validation)
        print(json.dumps(validation["excluded_and_why"], indent=2))
        return 0
    else:
        summary = execute(output)

    (output / "sensitivity_report.md").write_text(
        _report(summary), encoding="utf-8", newline="\n"
    )
    generated = ROOT / "artifacts/generated"
    generated.mkdir(parents=True, exist_ok=True)
    (generated / "uncertainty.tex").write_text(
        _latex(summary), encoding="utf-8", newline="\n"
    )
    print(f"wrote {output / 'summary.json'}")
    print(f"wrote {output / 'sensitivity_report.md'}")
    print(f"wrote {generated / 'uncertainty.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
