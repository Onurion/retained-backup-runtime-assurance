"""Route-contract sensitivity (Analysis.pdf action 12).

Varies the route contract one factor at a time from the baseline and reports what
the proposed architecture then achieves, including a route-free stress test in
which only goals and the map are supplied.

Every attempt is recorded with its admission outcome, so the denominator is the
number of contracts *attempted* under each setting, not the number that happened
to pass preflight.

Usage
-----
    python run_route_sensitivity.py --validate
    python run_route_sensitivity.py --execute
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
from ma_revision.provenance import (  # noqa: E402
    assert_seed_in_tier,
    campaign_directory,
    provenance_stamp,
    write_json_guarded,
)
from ma_revision.route_variants import (  # noqa: E402
    SETTINGS,
    apply_setting,
    route_information_summary,
    setting_applies,
)

CAMPAIGN = "route_sensitivity_v1"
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
    "braking_gain": 3.0,
    "hocbf_robust_margin": 0.01,
}

#: Obstacle families at three team sizes. Fixed before execution.
BLOCKS = (
    (4, "obstacle", 77400, 77404, 50.0),
    (6, "radial_obstacle", 77410, 77414, 75.0),
    (8, "radial_obstacle", 77420, 77423, 100.0),
)


def cases() -> list[CaseSpec]:
    specs: list[CaseSpec] = []
    for agents, family, start, end, duration in BLOCKS:
        for seed in range(start, end + 1):
            noise_seed = seed + 500
            assert_seed_in_tier(seed, SEED_DOMAIN, kind="scenario")
            assert_seed_in_tier(noise_seed, SEED_DOMAIN, kind="noise")
            specs.append(
                CaseSpec(
                    case_id=f"rs_n{agents}_{family}_{seed}",
                    agents=agents,
                    family=family,
                    scenario_seed=seed,
                    noise_seed=noise_seed,
                    duration_seconds=duration,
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
    applicable = 0
    for spec in specs:
        for setting in SETTINGS:
            ok, _ = setting_applies(setting, spec.family)
            applicable += int(ok)
    return {
        "protocol": "wp2_route_sensitivity_v1",
        "design": "one factor at a time from the baseline contract",
        "settings": [
            {k: v for k, v in setting.items() if k != "requires_clearance_parameter"}
            for setting in SETTINGS
        ],
        "cases": [spec.as_dict() for spec in specs],
        "expected_rows": applicable,
        "denominator_policy": (
            "Every attempted contract is recorded with its admission outcome. A "
            "setting that cannot produce an admissible contract is reported as "
            "such; it is not replaced by one that can."
        ),
        "interpretation_rules": [
            "If progress depends strongly on the contract, state the supported "
            "route class explicitly rather than hiding the dependence.",
            "A setting that degrades performance is reported, not dropped.",
            "The route-free setting is a stress test, not a claim that the "
            "architecture is route-free.",
        ],
    }


def execute(output: Path) -> dict:
    runtime = load_runtime()
    scenario_class = None
    bounds = bounds_from(runtime, UNCERTAINTY)
    noise = noise_from(runtime, UNCERTAINTY)
    learning_kwargs = {
        "hocbf_robust_margin": float(CONTROLLER["hocbf_robust_margin"]),
        "qp_deadline_ms": 20.0,
    }
    simulate_kwargs = _proposed_kwargs()

    summary: dict = {
        "protocol": "wp2_route_sensitivity_v1",
        "status": "running",
        "provenance": provenance_stamp(
            tier=TIER,
            campaign=CAMPAIGN,
            configuration={
                "controller": CONTROLLER,
                "uncertainty": UNCERTAINTY,
                "settings": [setting["id"] for setting in SETTINGS],
                "blocks": [list(map(str, block)) for block in BLOCKS],
            },
            seed_domain=SEED_DOMAIN,
            notes="One-factor-at-a-time route-contract sensitivity, including a "
                  "route-free stress test.",
        ),
        "design": validate()["design"],
        "settings": validate()["settings"],
        "denominator_policy": validate()["denominator_policy"],
        "rows": [],
    }
    summary_path = output / "summary.json"
    write_json_guarded(summary_path, summary)

    specs = cases()
    total = sum(
        1 for spec in specs for setting in SETTINGS
        if setting_applies(setting, spec.family)[0]
    )
    index = 0
    started = perf_counter()
    for spec in specs:
        for setting in SETTINGS:
            ok, reason = setting_applies(setting, spec.family)
            if not ok:
                summary["rows"].append(
                    {
                        "case_id": spec.case_id,
                        "agents": spec.agents,
                        "family": spec.family,
                        "setting": setting["id"],
                        "factor": setting["factor"],
                        "applicable": False,
                        "not_applicable_reason": reason,
                    }
                )
                continue
            index += 1
            payload: dict = {
                "case_id": spec.case_id,
                "agents": spec.agents,
                "family": spec.family,
                "scenario_seed": spec.scenario_seed,
                "noise_seed": spec.noise_seed,
                "duration_seconds": spec.duration_seconds,
                "setting": setting["id"],
                "factor": setting["factor"],
                "setting_label": setting["label"],
                "applicable": True,
            }
            # --- build the contract under this setting -----------------
            try:
                base, params = build_case(
                    runtime, spec, bounds,
                    route_center_clearance=setting["clearance"],
                    terminal_construction_slack=float(
                        CONTROLLER["terminal_construction_slack_m"]
                    ),
                )
            except Exception as error:
                payload.update(
                    admitted=False,
                    rejection_reason="generator_failure",
                    detail=f"{type(error).__name__}: {error}",
                )
                summary["rows"].append(payload)
                write_json_guarded(summary_path, summary)
                print(f"[{index:03d}/{total:03d}] {spec.case_id} {setting['id']} "
                      f"generator_failure", flush=True)
                continue
            if scenario_class is None:
                scenario_class = type(base)
            scenario = apply_setting(base, setting, scenario_class)
            effective = (
                runtime["default_multi_uav_params"](spec.agents)
                if params is None else tuple(params)
            )
            payload["route_information"] = route_information_summary(scenario)

            # --- terminal preflight, recorded either way ---------------
            certificate = runtime["certify_hover_terminal_set"](
                scenario, effective, bounds
            )
            payload["terminal_admitted"] = bool(certificate.admitted)
            if not certificate.admitted:
                payload.update(
                    admitted=False,
                    rejection_reason="terminal_preflight_failure",
                    detail="; ".join(certificate.reasons)[:300],
                )
                summary["rows"].append(payload)
                write_json_guarded(summary_path, summary)
                print(f"[{index:03d}/{total:03d}] {spec.case_id} {setting['id']} "
                      f"terminal_preflight_failure", flush=True)
                continue
            payload["admitted"] = True

            row = run_row(
                runtime, spec, setting["id"], simulate_kwargs,
                scenario=scenario, params=effective, bounds=bounds, noise=noise,
                learning_kwargs=learning_kwargs, collect_attempts=False,
            )
            payload.update(
                metrics=row.metrics, extended=row.extended,
                exception=row.exception, wall_seconds=row.wall_seconds,
            )
            summary["rows"].append(payload)
            write_json_guarded(summary_path, summary)
            status = (
                "EXCEPTION" if row.exception
                else ("ok" if row.extended["safe_plus_goal_completion"] == 1.0
                      else "incomplete")
            )
            print(
                f"[{index:03d}/{total:03d}] {spec.case_id} {setting['id']:20s} "
                f"{status} ({row.wall_seconds:.1f}s, "
                f"{perf_counter() - started:.0f}s total)",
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
    print(f"validated {validation['protocol']}: {len(validation['cases'])} cases, "
          f"{len(SETTINGS)} settings, {validation['expected_rows']} applicable rows")

    output = campaign_directory(TIER, CAMPAIGN)
    if arguments.validate or not arguments.execute:
        write_json_guarded(output / "validation.json", validation)
        print(f"wrote {output / 'validation.json'}")
        return 0

    execute(output)
    print(f"wrote {output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
