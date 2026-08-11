"""Independent-stopping baseline fairness audit (Analysis.pdf action 6).

Measures three things the manuscript currently asserts without evidence:

* how often the ``D0`` baseline fails to be *constructed* rather than failing the
  task, reported as a separate category;
* whether giving the baseline an unbounded planning budget changes that;
* whether either configuration is reproducible, by repeating every run.

Usage
-----
    python run_independent_stop_fairness.py --validate
    python run_independent_stop_fairness.py --execute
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
    generate_and_preflight,
    load_runtime,
    noise_from,
    route_generation_summary,
    run_row,
)
from ma_revision.independent_stop import (  # noqa: E402
    DIAGNOSIS,
    arm_definitions,
    classify_failure,
    run_signature,
)
from ma_revision.provenance import (  # noqa: E402
    assert_seed_in_tier,
    campaign_directory,
    provenance_stamp,
    write_json_guarded,
)

CAMPAIGN = "independent_stop_fairness_v1"
TIER = "ablations"
SEED_DOMAIN = "ablations"
REPEATS = 3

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
    "hocbf_robust_margin": 0.01,
}

#: Dense sizes, where the frozen campaign's D0 failures concentrate. Fixed
#: before execution; the seeds are a fresh slice of the ablations band.
BLOCKS = (
    (4, ("rrs_intersection", "obstacle"), 77300, 77303, 50.0),
    (6, ("radial_intersection", "radial_obstacle"), 77310, 77313, 75.0),
    (8, ("radial_intersection", "radial_obstacle"), 77320, 77323, 100.0),
)


def cases() -> list[CaseSpec]:
    specs: list[CaseSpec] = []
    for agents, families, start, end, duration in BLOCKS:
        for index, seed in enumerate(range(start, end + 1)):
            family = families[index % len(families)]
            noise_seed = seed + 500
            assert_seed_in_tier(seed, SEED_DOMAIN, kind="scenario")
            assert_seed_in_tier(noise_seed, SEED_DOMAIN, kind="noise")
            specs.append(
                CaseSpec(
                    case_id=f"is_n{agents}_{family}_{seed}",
                    agents=agents,
                    family=family,
                    scenario_seed=seed,
                    noise_seed=noise_seed,
                    duration_seconds=duration,
                )
            )
    return specs


def validate() -> dict:
    arms = arm_definitions(CONTROLLER)
    specs = cases()
    return {
        "protocol": "wp2_independent_stop_fairness_v1",
        "diagnosis": DIAGNOSIS,
        "arms": {
            name: {"label": arm["label"], "family": arm["family"],
                   "qp_deadline_ms": arm["learning"]["qp_deadline_ms"]}
            for name, arm in arms.items()
        },
        "repeats": REPEATS,
        "cases": [spec.as_dict() for spec in specs],
        "expected_rows": len(specs) * len(arms) * REPEATS,
        "why_repeats": (
            "The deployed D0 configuration derives its planning budget from a "
            "measured solve time, so its behaviour can depend on wall-clock "
            "jitter. Repeating every run measures that instead of assuming it "
            "away, and P at the same budget acts as a control."
        ),
    }


def execute(output: Path) -> dict:
    runtime = load_runtime()
    arms = arm_definitions(CONTROLLER)
    bounds = bounds_from(runtime, UNCERTAINTY)
    noise = noise_from(runtime, UNCERTAINTY)

    summary: dict = {
        "protocol": "wp2_independent_stop_fairness_v1",
        "status": "running",
        "provenance": provenance_stamp(
            tier=TIER,
            campaign=CAMPAIGN,
            configuration={"controller": CONTROLLER, "uncertainty": UNCERTAINTY,
                           "blocks": [list(map(str, block)) for block in BLOCKS],
                           "repeats": REPEATS},
            seed_domain=SEED_DOMAIN,
            notes="Independent-stopping baseline fairness and reproducibility audit.",
        ),
        "diagnosis": DIAGNOSIS,
        "repeats": REPEATS,
        "arms": {
            name: {"label": arm["label"], "family": arm["family"],
                   "simulate_kwargs": arm["simulate"],
                   "learning_kwargs": arm["learning"]}
            for name, arm in arms.items()
        },
        "route_generation_summary": {},
        "rows": [],
    }
    summary_path = output / "summary.json"
    write_json_guarded(summary_path, summary)

    records = []
    admitted = []
    for spec in cases():
        record, scenario, params = generate_and_preflight(
            runtime, spec, bounds,
            route_center_clearance=CONTROLLER["route_center_clearance_m"],
            terminal_construction_slack=CONTROLLER["terminal_construction_slack_m"],
        )
        records.append(record)
        if record.admitted:
            admitted.append((spec, scenario, params))
    summary["route_generation_summary"] = route_generation_summary(records)
    write_json_guarded(summary_path, summary)
    print(f"route generation: {summary['route_generation_summary']['admitted']}"
          f"/{summary['route_generation_summary']['attempts']} admitted", flush=True)

    total = len(admitted) * len(arms) * REPEATS
    index = 0
    started = perf_counter()
    for spec, scenario, params in admitted:
        for name, arm in arms.items():
            for repeat in range(REPEATS):
                index += 1
                row = run_row(
                    runtime, spec, name, arm["simulate"],
                    scenario=scenario, params=params, bounds=bounds, noise=noise,
                    learning_kwargs=arm["learning"], collect_attempts=False,
                )
                payload = row.as_dict()
                payload["repeat"] = repeat
                payload["family"] = arm["family"]
                payload["failure_category"] = classify_failure(payload)
                payload["signature"] = run_signature(payload)
                summary["rows"].append(payload)
                write_json_guarded(summary_path, summary)
                print(
                    f"[{index:03d}/{total:03d}] {spec.case_id} {name} r{repeat} "
                    f"{payload['failure_category']} "
                    f"({row.wall_seconds:.1f}s, {perf_counter() - started:.0f}s total)",
                    flush=True,
                )
    summary["status"] = "complete"
    write_json_guarded(summary_path, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--execute", action="store_true")
    arguments = parser.parse_args(argv)

    validation = validate()
    print(f"validated {validation['protocol']}: {len(validation['cases'])} cases x "
          f"{len(validation['arms'])} arms x {REPEATS} repeats = "
          f"{validation['expected_rows']} rows")

    output = campaign_directory(TIER, CAMPAIGN)
    if arguments.validate or not arguments.execute:
        write_json_guarded(output / "validation.json", validation)
        print(json.dumps(validation["diagnosis"], indent=2))
        return 0

    execute(output)
    print(f"wrote {output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
