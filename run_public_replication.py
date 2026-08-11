"""Public replication campaign with complete raw artifacts.

Implements Analysis.pdf action 11. The frozen protected campaign is untouched.
This campaign re-runs its five primary conditions on independently drawn public
seeds and archives the raw trajectories the protected campaign does not retain,
so every headline claim can be recomputed from raw data rather than trusted.

Usage
-----
    python run_public_replication.py --validate
    python run_public_replication.py --smoke      # harness check, development seeds
    python run_public_replication.py --execute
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
from ma_revision.provenance import (  # noqa: E402
    assert_seed_in_tier,
    campaign_directory,
    provenance_stamp,
    write_json_guarded,
)
from ma_revision.replication import (  # noqa: E402
    ARCHIVED_ARRAYS,
    CONDITION_LABELS,
    PRIMARY_CONDITIONS,
    archive_trajectory,
    condition_kwargs,
    load_protected_conditions,
)

DEFAULT_CONFIG = (
    ROOT / "configs/ma_isrl/wp2_coordinated_backup/public_replication_v1.json"
)
CAMPAIGN = "public_replication_v1"
SMOKE_CAMPAIGN = "public_replication_harness_smoke"
TIER = "replication"
SEED_DOMAIN = "replication"


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def expand_cases(config: dict, *, seed_domain: str = SEED_DOMAIN) -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    for block in config["randomized_blocks"]:
        families = block["families_by_parity"]
        for index, seed in enumerate(
            range(int(block["scenario_seed_start"]), int(block["scenario_seed_end"]) + 1)
        ):
            family = families[index % len(families)]
            noise_seed = seed + int(block["noise_seed_offset"])
            assert_seed_in_tier(seed, seed_domain, kind="scenario")
            assert_seed_in_tier(noise_seed, seed_domain, kind="noise")
            cases.append(
                CaseSpec(
                    case_id=f"rp_n{block['agents']}_{family}_{seed}",
                    agents=int(block["agents"]),
                    family=family,
                    scenario_seed=int(seed),
                    noise_seed=int(noise_seed),
                    duration_seconds=float(block["duration_seconds"]),
                )
            )
    return cases


def _smoke_cases() -> list[CaseSpec]:
    """Harness check on development seeds, so replication seeds stay untouched."""

    specs = [
        CaseSpec("smoke_n2_crossing_72000", 2, "crossing", 72000, 72500, 6.0),
        CaseSpec("smoke_n4_obstacle_72001", 4, "obstacle", 72001, 72501, 8.0),
    ]
    for spec in specs:
        assert_seed_in_tier(spec.scenario_seed, "development", kind="scenario")
        assert_seed_in_tier(spec.noise_seed, "development", kind="noise")
    return specs


def validate(config: dict) -> dict:
    protected = load_protected_conditions()
    controller = config["controller"]
    if list(config["conditions"]) != list(PRIMARY_CONDITIONS):
        raise ValueError(
            f"configuration declares conditions {config['conditions']} but the "
            f"protected campaign's primary set is {list(PRIMARY_CONDITIONS)}"
        )
    resolved = {}
    for condition in PRIMARY_CONDITIONS:
        safety, legacy, kwargs = condition_kwargs(protected, condition, controller)
        if legacy:
            raise ValueError(
                f"condition {condition} requests the legacy route contract; the "
                "replication uses the vehicle-inflated contract throughout"
            )
        resolved[condition] = {
            "label": CONDITION_LABELS[condition],
            "safety_enabled": bool(safety),
            "simulate_kwargs": kwargs,
        }
    cases = expand_cases(config)
    expected = config["expected_counts"]
    if len(cases) != int(expected["cases"]):
        raise ValueError(
            f"expanded {len(cases)} cases but the frozen configuration expects "
            f"{expected['cases']}"
        )
    if len(cases) * len(PRIMARY_CONDITIONS) != int(expected["rows"]):
        raise ValueError("expanded row count disagrees with the frozen configuration")
    return {
        "protocol": config["protocol"],
        "relationship_to_protected": config["relationship_to_protected"],
        "conditions": resolved,
        "conditions_source": (
            "imported verbatim from run_wp2_manuscript_protected.py::_condition_kwargs"
        ),
        "archived_arrays": dict(ARCHIVED_ARRAYS),
        "cases": [case.as_dict() for case in cases],
        "expected_rows": len(cases) * len(PRIMARY_CONDITIONS),
    }


def execute(
    config: dict,
    output: Path,
    *,
    cases: list[CaseSpec],
    archive: bool,
    campaign: str,
) -> dict:
    runtime = load_runtime()
    protected = load_protected_conditions()
    controller = config["controller"]
    bounds = bounds_from(runtime, config["uncertainty"])
    noise = noise_from(runtime, config["uncertainty"])
    learning_kwargs = {
        "hocbf_robust_margin": float(controller["hocbf_robust_margin"]),
        "qp_deadline_ms": 20.0,
    }

    summary: dict = {
        "protocol": config["protocol"],
        "status": "running",
        "provenance": provenance_stamp(
            tier=TIER,
            campaign=campaign,
            configuration=config,
            seed_domain=SEED_DOMAIN,
            notes=(
                "Public replication of the frozen protected campaign's five "
                "primary conditions on independently drawn seeds, with complete "
                "raw trajectory archives."
            ),
        ),
        "relationship_to_protected": config["relationship_to_protected"],
        "conditions_source": (
            "imported verbatim from run_wp2_manuscript_protected.py::_condition_kwargs"
        ),
        "archived_arrays": dict(ARCHIVED_ARRAYS),
        "route_generation": [],
        "route_generation_summary": {},
        "rows": [],
        "case_count_requested": len(cases),
    }
    summary_path = output / "summary.json"
    write_json_guarded(summary_path, summary)

    records = []
    admitted: list[tuple[CaseSpec, object, tuple]] = []
    for case in cases:
        record, scenario, params = generate_and_preflight(
            runtime,
            case,
            bounds,
            route_center_clearance=float(controller["route_center_clearance_m"]),
            minimum_route_clearance_m=float(
                config["preflight"]["minimum_route_clearance_m"]
            ),
            terminal_construction_slack=float(
                controller["terminal_construction_slack_m"]
            ),
        )
        records.append(record)
        if record.admitted:
            admitted.append((case, scenario, params))
    summary["route_generation"] = [record.as_dict() for record in records]
    summary["route_generation_summary"] = route_generation_summary(records)
    summary["case_count_admitted"] = len(admitted)
    write_json_guarded(summary_path, summary)
    print(
        f"route generation: {summary['route_generation_summary']['admitted']}"
        f"/{summary['route_generation_summary']['attempts']} admitted",
        flush=True,
    )

    trajectory_root = output / "trajectories"
    manifest: list[dict] = []
    total = len(admitted) * len(PRIMARY_CONDITIONS)
    index = 0
    started = perf_counter()
    for case, scenario, params in admitted:
        # Geometry needed to recompute safety from the archive alone.
        scenario_record = {
            "case_id": case.case_id,
            "minimum_separation_m": float(scenario.minimum_separation),
            "vehicle_radius_m": float(scenario.vehicle_radius),
            "obstacles": [
                {
                    "center": [float(value) for value in obstacle.center],
                    "effective_radius": float(obstacle.effective_radius),
                }
                for obstacle in scenario.obstacles
            ],
        }
        for condition in PRIMARY_CONDITIONS:
            index += 1
            safety, _, kwargs = condition_kwargs(protected, condition, controller)
            row = run_row(
                runtime,
                case,
                condition,
                kwargs,
                scenario=scenario,
                params=params,
                bounds=bounds,
                noise=noise,
                learning_kwargs=learning_kwargs,
                collect_attempts=(condition == "P"),
                safety_enabled=safety,
                keep_result=archive,
            )
            payload = row.as_dict()
            payload["scenario_geometry"] = scenario_record
            if archive and row.exception is None and row.result is not None:
                entry = archive_trajectory(
                    row.result,
                    trajectory_root / f"{case.case_id}__{condition}.npz",
                    case_id=case.case_id,
                    condition=condition,
                    relative_to=output,
                )
                manifest.append(entry.as_dict())
                payload["trajectory_archive"] = entry.path
            row.result = None  # release the simulation before the next row
            summary["rows"].append(payload)
            write_json_guarded(summary_path, summary)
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
                f"[{index:03d}/{total:03d}] {case.case_id} {condition} {status} "
                f"({row.wall_seconds:.1f}s, {perf_counter() - started:.0f}s total)",
                flush=True,
            )

    summary["status"] = "complete"
    summary["trajectory_archive_count"] = len(manifest)
    summary["trajectory_archive_bytes"] = sum(item["bytes"] for item in manifest)
    write_json_guarded(summary_path, summary)
    if archive:
        write_json_guarded(
            output / "trajectory_manifest.json",
            {
                "campaign": campaign,
                "archived_arrays": dict(ARCHIVED_ARRAYS),
                "dtype": "float32 for floating arrays, bool for flags",
                "entry_count": len(manifest),
                "total_bytes": sum(item["bytes"] for item in manifest),
                "entries": manifest,
            },
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="check the harness on development seeds, leaving replication seeds untouched",
    )
    arguments = parser.parse_args(argv)
    config = load_config(arguments.config)

    validation = validate(config)
    print(
        f"validated {config['protocol']}: {len(validation['cases'])} cases x "
        f"{len(PRIMARY_CONDITIONS)} conditions = {validation['expected_rows']} rows"
    )
    print(f"  conditions: {validation['conditions_source']}")

    if arguments.smoke:
        output = campaign_directory("development", SMOKE_CAMPAIGN)
        execute(
            config,
            output,
            cases=_smoke_cases(),
            archive=True,
            campaign=SMOKE_CAMPAIGN,
        )
        print(f"harness smoke complete; wrote {output / 'summary.json'}")
        return 0

    output = campaign_directory(TIER, CAMPAIGN)
    if arguments.validate or not arguments.execute:
        write_json_guarded(output / "validation.json", validation)
        print(f"wrote {output / 'validation.json'}")
        return 0

    if (output / "summary.json").exists():
        existing = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        if existing.get("status") == "complete":
            print(
                "the public replication campaign is already complete; it is frozen "
                "and is not rerun. Delete nothing — report the existing result.",
                file=sys.stderr,
            )
            return 2

    execute(
        config,
        output,
        cases=expand_cases(config),
        archive=bool(config["artifacts"]["archive_trajectories"]),
        campaign=CAMPAIGN,
    )
    print(f"wrote {output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
