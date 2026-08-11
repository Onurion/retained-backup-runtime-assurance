"""Proposed architecture versus a receding-horizon robust predictive baseline.

Implements Analysis.pdf action 9. The baseline is a centralised receding-horizon
robust tube predictive controller with a terminal safe set, built from the
repository's own certification stack so that every safety and actuation
constraint is matched. Its unavoidable mismatches are enumerated in
``ma_revision.predictive_baseline`` and reproduced in the campaign summary.

Usage
-----
    python run_predictive_baseline.py --validate
    python run_predictive_baseline.py --execute
    python run_predictive_baseline.py --execute --limit-cases 2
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
from ma_revision.predictive_baseline import (  # noqa: E402
    MISMATCHES,
    RECEDING_HORIZON_PREFIX_STEPS,
    arm_definitions,
    assert_arms_are_matched,
    counterfactual_uncertified_samples,
)
from ma_revision.provenance import (  # noqa: E402
    assert_seed_in_tier,
    campaign_directory,
    provenance_stamp,
    write_json_guarded,
)

DEFAULT_CONFIG = (
    ROOT / "configs/ma_isrl/wp2_coordinated_backup/predictive_baseline_v1.json"
)
CAMPAIGN = "predictive_baseline_v1"
TIER = "ablations"
SEED_DOMAIN = "ablations"


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def expand_cases(config: dict) -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    for block in config["randomized_blocks"]:
        families = block["families_by_parity"]
        for index, seed in enumerate(
            range(int(block["scenario_seed_start"]), int(block["scenario_seed_end"]) + 1)
        ):
            family = families[index % len(families)]
            noise_seed = seed + int(block["noise_seed_offset"])
            assert_seed_in_tier(seed, SEED_DOMAIN, kind="scenario")
            assert_seed_in_tier(noise_seed, SEED_DOMAIN, kind="noise")
            cases.append(
                CaseSpec(
                    case_id=f"pb_n{block['agents']}_{family}_{seed}",
                    agents=int(block["agents"]),
                    family=family,
                    scenario_seed=int(seed),
                    noise_seed=int(noise_seed),
                    duration_seconds=float(block["duration_seconds"]),
                )
            )
    return cases


def validate(config: dict) -> dict:
    arms = arm_definitions(config["controller"])
    assert_arms_are_matched(arms)
    if set(config["arms"]) != set(arms):
        raise ValueError(
            f"configuration declares arms {sorted(config['arms'])} but the code "
            f"defines {sorted(arms)}"
        )
    predictive = {name for name, arm in arms.items() if arm["family"] == "predictive"}
    if predictive != set(config["predictive_arms"]):
        raise ValueError("configuration and code disagree about the predictive arms")
    if int(config["receding_horizon"]["prefix_steps"]) != RECEDING_HORIZON_PREFIX_STEPS:
        raise ValueError("configuration and code disagree about the commitment horizon")
    cases = expand_cases(config)
    expected = config["expected_counts"]
    if len(cases) != int(expected["cases"]):
        raise ValueError(
            f"expanded {len(cases)} cases but the frozen configuration expects "
            f"{expected['cases']}"
        )
    if len(cases) * len(arms) != int(expected["rows"]):
        raise ValueError("expanded row count disagrees with the frozen configuration")
    return {
        "protocol": config["protocol"],
        "baseline_selection": config["baseline_selection"],
        "documented_mismatches": list(MISMATCHES),
        "cases": [case.as_dict() for case in cases],
        "arms": {
            name: {"label": arm["label"], "family": arm["family"]}
            for name, arm in arms.items()
        },
        "expected_rows": len(cases) * len(arms),
    }


def execute(config: dict, output: Path, *, limit_cases: int | None) -> dict:
    runtime = load_runtime()
    arms = arm_definitions(config["controller"])
    assert_arms_are_matched(arms)
    controller = config["controller"]
    threshold_ms = float(config["reporting"]["control_threshold_ms"])
    bounds = bounds_from(runtime, config["uncertainty"])
    noise = noise_from(runtime, config["uncertainty"])

    cases = expand_cases(config)
    if limit_cases is not None:
        cases = cases[:limit_cases]

    summary: dict = {
        "protocol": config["protocol"],
        "status": "running",
        "provenance": provenance_stamp(
            tier=TIER,
            campaign=CAMPAIGN,
            configuration=config,
            seed_domain=SEED_DOMAIN,
            notes=(
                "Proposed retained-backup architecture against a matched "
                "receding-horizon robust tube predictive baseline. Frozen before "
                "execution."
            ),
        ),
        "baseline_selection": config["baseline_selection"],
        "documented_mismatches": list(MISMATCHES),
        "arms": {
            name: {
                "label": arm["label"],
                "family": arm["family"],
                "simulate_kwargs": arm["simulate"],
                "learning_kwargs": arm["learning"],
            }
            for name, arm in arms.items()
        },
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

    total = len(admitted) * len(arms)
    index = 0
    started = perf_counter()
    for case, scenario, params in admitted:
        for name, arm in arms.items():
            index += 1
            row = run_row(
                runtime,
                case,
                name,
                arm["simulate"],
                scenario=scenario,
                params=params,
                bounds=bounds,
                noise=noise,
                learning_kwargs=arm["learning"],
                threshold_ms=threshold_ms,
                collect_attempts=False,
            )
            payload = row.as_dict()
            payload["family"] = arm["family"]
            if row.exception is None:
                # Re-derive the counterfactual from the same simulation the row
                # already produced, without a second run.
                payload["counterfactual"] = _counterfactual_from_extended(row)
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
                f"[{index:03d}/{total:03d}] {case.case_id} {name} {status} "
                f"({row.wall_seconds:.1f}s, {perf_counter() - started:.0f}s total)",
                flush=True,
            )
    summary["status"] = "complete"
    write_json_guarded(summary_path, summary)
    return summary


def _counterfactual_from_extended(row) -> dict:
    """Counterfactual uncertified-sample count, from the recorded metrics.

    ``extended_metrics`` already records candidate attempts and acceptances with
    the same derivation as
    ``predictive_baseline.counterfactual_uncertified_samples``, so the quantity
    is read back rather than recomputed from a second simulation.
    """

    extended = row.extended
    attempts = int(extended["candidate_attempts"])
    accepted = int(extended["candidate_accepted"])
    samples = int(extended["control_samples"])
    return {
        "solve_attempts": attempts,
        "solves_installed": accepted,
        "solves_not_installed": attempts - accepted,
        "solves_timed_out": int(extended["candidate_rejected_timeout"]),
        "solves_infeasible": int(extended["candidate_rejected_invalid"]),
        "counterfactual_uncertified_samples": attempts - accepted,
        "counterfactual_uncertified_fraction": (
            float((attempts - accepted) / samples) if samples else 0.0
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--limit-cases", type=int, default=None)
    arguments = parser.parse_args(argv)
    config = load_config(arguments.config)

    validation = validate(config)
    print(
        f"validated {config['protocol']}: {len(validation['cases'])} cases x "
        f"{len(validation['arms'])} arms = {validation['expected_rows']} rows"
    )
    for mismatch in validation["documented_mismatches"]:
        print(f"  mismatch: {mismatch}")

    output = campaign_directory(TIER, CAMPAIGN)
    if arguments.validate or not arguments.execute:
        write_json_guarded(output / "validation.json", validation)
        print(f"wrote {output / 'validation.json'}")
        return 0

    execute(config, output, limit_cases=arguments.limit_cases)
    print(f"wrote {output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
