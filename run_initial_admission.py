"""Initialisation and pre-takeoff admission (Analysis.pdf section 4.12F).

Every safety claim in the paper is conditional on initial admission. The
manuscript stated that admission exists and that failure raises an error, but
never how often it fails, how long the construction takes, or what happens when
no plan is found. This campaign measures all three.

Design. Each row offers one initial state to the deployed controller and runs
only long enough to build the startup plan and apply the first command
(``PROBE_DURATION_SECONDS``); the mission itself is not simulated, because the
mission is not what is being measured. Admission is exercised across a fixed
grid of team sizes and families, and across a predefined uncertainty ladder --
the ladder matters because at nominal uncertainty admission is expected to
succeed everywhere, and a study that only reported that would say nothing about
the fail-closed behaviour it exists to characterise.

Denominators. A seed whose *route contract* cannot be generated was never
offered to the controller, and is reported as such rather than counted as an
admission failure; attributing a route-planning limitation to the certificate
would misstate both.

Usage
-----
    python run_initial_admission.py --validate
    python run_initial_admission.py --execute
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ma_revision.campaign import (  # noqa: E402
    CaseSpec,
    bounds_from,
    build_case,
    load_runtime,
    noise_from,
    run_row,
)
from ma_revision.initial_admission import (  # noqa: E402
    ADMISSION_GATES,
    PROBE_DURATION_SECONDS,
    STARTUP_TIME_METRIC,
    admission_outcome,
    gate_documentation,
)
from ma_revision.provenance import (  # noqa: E402
    assert_seed_in_tier,
    campaign_directory,
    provenance_stamp,
    write_json_guarded,
)

CAMPAIGN = "initial_admission_v1"
TIER = "sensitivity"
SEED_DOMAIN = "ablations"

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
    "hocbf_robust_margin": 0.01,
}

#: Fixed before execution. Twelve initial states per (team size, family).
BLOCKS = (
    (2, "crossing", 77204),
    (2, "terminal_admissible_obstacle", 77216),
    (4, "rrs_intersection", 77228),
    (4, "obstacle", 77240),
    (6, "radial_intersection", 77252),
    (6, "radial_obstacle", 77264),
    (8, "radial_intersection", 77276),
    (8, "radial_obstacle", 77288),
)
SEEDS_PER_BLOCK = 12

#: Predefined uncertainty ladder, fixed before execution and not adjusted
#: afterwards. 1.0 is the deployed bound.
SCALES = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

#: Second stage, declared after the first ladder located the admission
#: boundary between 3.0 and 4.0 and before this ladder was executed. Its
#: only purpose is to narrow that interval; it is reported as a separate
#: campaign so the first ladder stays exactly as it was pre-registered.
REFINEMENT_SCALES = (3.0, 3.2, 3.4, 3.6, 3.8, 4.0)
REFINEMENT_CAMPAIGN = "initial_admission_refinement_v1"


def cases() -> list[CaseSpec]:
    specs: list[CaseSpec] = []
    for agents, family, start in BLOCKS:
        for offset in range(SEEDS_PER_BLOCK):
            seed = start + offset
            noise_seed = 77500 + (seed - 77204)
            assert_seed_in_tier(seed, SEED_DOMAIN, kind="scenario")
            assert_seed_in_tier(noise_seed, SEED_DOMAIN, kind="noise")
            specs.append(
                CaseSpec(
                    case_id=f"ia_n{agents}_{family}_{seed}",
                    agents=agents,
                    family=family,
                    scenario_seed=seed,
                    noise_seed=noise_seed,
                    duration_seconds=PROBE_DURATION_SECONDS,
                )
            )
    return specs


def _proposed_kwargs() -> dict:
    return {
        "successor_feasibility_enabled": True,
        "terminal_hover_backup_enabled": True,
        "coordinated_backup_enabled": True,
        "coordinated_prefix_steps": int(CONTROLLER["mission_prefix_steps"]),
        "coordinated_terminal_guidance_slack": float(
            CONTROLLER["terminal_guidance_slack_m"]
        ),
        "coordinated_incremental_planner_enabled": True,
        "coordinated_measurement_tube_reset_enabled": True,
        "coordinated_handoff_lead_steps": int(CONTROLLER["handoff_lead_steps"]),
        "coordinated_planner_expansion_quota": int(
            CONTROLLER["expansion_quota_per_sample"]
        ),
    }


def validate() -> dict:
    specs = cases()
    return {
        "protocol": "wp2_initial_admission_v1",
        "design": (
            "One row per (initial state, uncertainty scale). Each row runs only "
            "long enough to build the startup plan and apply the first command."
        ),
        "cases": [spec.as_dict() for spec in specs],
        "scales": list(SCALES),
        "expected_rows": len(specs) * len(SCALES),
        "probe_duration_seconds": PROBE_DURATION_SECONDS,
        "gates": {gate: entry["meaning"] for gate, entry in ADMISSION_GATES.items()},
        "gate_documentation": gate_documentation(),
        "denominator_policy": (
            "A seed whose route contract cannot be generated was never offered to "
            "the controller and is reported as contract_not_generated, not as an "
            "admission failure."
        ),
        "interpretation_rules": [
            "Admission failure is the designed fail-closed behaviour, not a "
            "safety failure: no command is applied and no trajectory is produced.",
            "The uncertainty ladder is a stress axis. Only scale 1.0 is the "
            "deployed configuration; the rest characterise where admission "
            "stops being possible.",
            "If admission never fails at any scale, that is reported as an "
            "unexercised gate rather than as evidence that it cannot fail.",
        ],
    }


def execute(output: Path, scales=SCALES, campaign: str = CAMPAIGN) -> dict:
    runtime = load_runtime()
    simulate_kwargs = _proposed_kwargs()
    learning_kwargs = {
        "hocbf_robust_margin": float(CONTROLLER["hocbf_robust_margin"]),
        "qp_deadline_ms": 20.0,
    }
    reference = validate()

    summary: dict = {
        "protocol": "wp2_initial_admission_v1",
        "status": "running",
        "provenance": provenance_stamp(
            tier=TIER,
            campaign=campaign,
            configuration={
                "controller": CONTROLLER,
                "uncertainty": UNCERTAINTY,
                "scales": list(scales),
                "blocks": [list(map(str, block)) for block in BLOCKS],
                "seeds_per_block": SEEDS_PER_BLOCK,
                "probe_duration_seconds": PROBE_DURATION_SECONDS,
            },
            seed_domain=SEED_DOMAIN,
            notes="Pre-takeoff admission rate, construction timing and "
                  "fail-closed behaviour over an uncertainty ladder.",
        ),
        "design": reference["design"],
        "scales": list(scales),
        "gates": reference["gates"],
        "gate_documentation": reference["gate_documentation"],
        "denominator_policy": reference["denominator_policy"],
        "interpretation_rules": reference["interpretation_rules"],
        "rows": [],
    }
    summary_path = output / "summary.json"
    write_json_guarded(summary_path, summary)

    specs = cases()
    total = len(specs) * len(scales)
    index = 0
    started = perf_counter()
    for spec in specs:
        for scale in scales:
            index += 1
            bounds = bounds_from(runtime, UNCERTAINTY, scale)
            noise = noise_from(runtime, UNCERTAINTY, scale)
            payload: dict = {
                "case_id": spec.case_id,
                "agents": spec.agents,
                "family": spec.family,
                "scenario_seed": spec.scenario_seed,
                "noise_seed": spec.noise_seed,
                "scale": float(scale),
            }
            try:
                scenario, params = build_case(
                    runtime, spec, bounds,
                    route_center_clearance=float(
                        CONTROLLER["route_center_clearance_m"]
                    ),
                    terminal_construction_slack=float(
                        CONTROLLER["terminal_construction_slack_m"]
                    ),
                )
            except Exception as error:  # contract generation, not admission
                payload.update(
                    contract_generated=False,
                    detail=f"{type(error).__name__}: {error}",
                )
                payload["outcome"] = admission_outcome(payload)
                summary["rows"].append(payload)
                write_json_guarded(summary_path, summary)
                print(f"[{index:04d}/{total:04d}] {spec.case_id} x{scale} "
                      f"{payload['outcome']}", flush=True)
                continue

            payload["contract_generated"] = True
            row = run_row(
                runtime, spec, "P", simulate_kwargs,
                scenario=scenario, params=params, bounds=bounds, noise=noise,
                learning_kwargs=learning_kwargs, collect_attempts=False,
            )
            record = row.as_dict()
            payload["exception"] = record.get("exception")
            payload["wall_ms"] = record.get("wall_ms")
            metrics = record.get("metrics") or {}
            payload["startup_plan_ms"] = metrics.get(STARTUP_TIME_METRIC)
            payload["outcome"] = admission_outcome(payload)
            summary["rows"].append(payload)
            write_json_guarded(summary_path, summary)
            print(f"[{index:04d}/{total:04d}] {spec.case_id} x{scale} "
                  f"{payload['outcome']} ({perf_counter() - started:.0f}s total)",
                  flush=True)

    summary["status"] = "complete"
    summary["elapsed_seconds"] = perf_counter() - started
    write_json_guarded(summary_path, summary)
    print(f"wrote {summary_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--validate", action="store_true")
    group.add_argument("--execute", action="store_true")
    group.add_argument("--refine", action="store_true",
                       help="run the declared refinement ladder into its own campaign")
    arguments = parser.parse_args(argv)

    if arguments.validate:
        print(json.dumps(validate(), indent=2)[:4000])
        return 0

    if arguments.refine:
        output = campaign_directory(TIER, REFINEMENT_CAMPAIGN)
        execute(output, REFINEMENT_SCALES, REFINEMENT_CAMPAIGN)
        return 0
    output = campaign_directory(TIER, CAMPAIGN)
    execute(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
