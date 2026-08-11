"""Retention fault injection (roadmap R-12).

Research question. Does retaining an executable certified continuation across a
failed replanning attempt actually preserve the ability to act, or is the
architecture's benefit already delivered by its planner?

Reviewer concern addressed. Until now no experiment isolated retention: every
arm of every campaign inherits the retained suffix, including both arms of the
predictive-scheduling ablation. The paper's central claim therefore rested on
the theorem and on construction alone.

Design. Two arms differ in exactly one property, checked by test. Both use the
same frozen planner, the same certificate, the same scenarios and the *same*
deterministic fault schedule, generated from the case seed and replayed
identically. At each replanning point the injected fault makes no freshly
certified plan available. The retained arm keeps flying its certified suffix;
the solve-dependent arm has none to fall back on and stops, recording the sample
at which no certified command existed.

Schedules are nested across fault rates: one uniform draw per replanning point
comes from the case seed alone, and a point is faulty at rate ``r`` exactly when
its draw is below ``r``. Raising the rate therefore adds faults without moving
the existing ones, so the trend across rates is a dose response on a single
schedule rather than a comparison of differently placed schedules.

Interpretation rule fixed before execution: a lost certified command is *not* a
collision. It is the loss of the ability to continue under assurance, which is
precisely the quantity the architecture claims to protect. Runs are stopped at
that point rather than continuing with an uncertified command.

Usage
-----
    python run_retention_faults.py --validate
    python run_retention_faults.py --execute
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ma_isrl import (  # noqa: E402
    FiniteHorizonBackupExecutor,
    build_coordinated_backup_plan,
    build_finite_horizon_backup_plan,
)
from ma_isrl.single_uav import rk4_step  # noqa: E402
from ma_revision.campaign import (  # noqa: E402
    CaseSpec,
    bounds_from,
    build_case,
    load_runtime,
)
from ma_revision.provenance import (  # noqa: E402
    assert_seed_in_tier,
    campaign_directory,
    provenance_stamp,
    write_json_guarded,
)
from ma_revision.retention import (  # noqa: E402
    ARMS,
    FaultSchedule,
    classify,
)

CAMPAIGN = "retention_faults_v1"
TIER = "ablations"
SEED_DOMAIN = "ablations"

SAMPLE_PERIOD = 0.02
UNCERTAINTY = {
    "position_error_inf_m": 0.005,
    "velocity_error_inf_mps": 0.01,
    "process_acceleration_inf_mps2": 0.03,
    "sample_period_seconds": SAMPLE_PERIOD,
}
CONTROLLER = {
    "mission_prefix_steps": 25,
    "terminal_guidance_slack_m": 0.02,
    "route_center_clearance_m": 0.25,
    "terminal_construction_slack_m": 0.02,
    "braking_gain": 3.0,
    "maximum_steps": 300,
}

#: Replanning cadence, in control samples. Fixed before execution.
REPLANNING_PERIOD = 25

#: Fault rates swept, fixed before execution. 0.0 is the no-fault control: the
#: two arms must be indistinguishable there, and if they are not the comparison
#: is invalid.
FAULT_RATES = (0.0, 0.25, 0.50, 1.00)

BLOCKS = (
    (2, "crossing", 77462),
    (4, "obstacle", 77466),
    (6, "radial_obstacle", 77470),
    (8, "radial_obstacle", 77474),
)
SEEDS_PER_BLOCK = 4


def cases() -> list[CaseSpec]:
    specs: list[CaseSpec] = []
    for agents, family, start in BLOCKS:
        for offset in range(SEEDS_PER_BLOCK):
            seed = start + offset
            noise_seed = 77800 + (seed - 77462)
            assert_seed_in_tier(seed, SEED_DOMAIN, kind="scenario")
            assert_seed_in_tier(noise_seed, SEED_DOMAIN, kind="noise")
            specs.append(
                CaseSpec(
                    case_id=f"rf_n{agents}_{family}_{seed}",
                    agents=agents,
                    family=family,
                    scenario_seed=seed,
                    noise_seed=noise_seed,
                    duration_seconds=float(CONTROLLER["maximum_steps"]) * SAMPLE_PERIOD,
                )
            )
    return specs


def _build_plan(states, previous, targets, active, scenario, params, bounds):
    stopping = build_finite_horizon_backup_plan(
        states, previous, scenario, params, bounds,
        maximum_steps=int(CONTROLLER["maximum_steps"]),
    )
    if not stopping.valid:
        return None
    plan = build_coordinated_backup_plan(
        states, previous, stopping.action(0, states), targets, active,
        scenario, params, bounds,
        mission_prefix_steps=int(CONTROLLER["mission_prefix_steps"]),
        maximum_steps=int(CONTROLLER["maximum_steps"]),
        braking_gain=float(CONTROLLER["braking_gain"]),
        terminal_guidance_slack=float(CONTROLLER["terminal_guidance_slack_m"]),
    )
    return plan if plan.valid else None


def run_case(spec: CaseSpec, scenario, params, bounds, arm: str,
             schedule: FaultSchedule) -> dict:
    carries_suffix = ARMS[arm]["carries_suffix"]
    count = scenario.agent_count
    states = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    previous = np.zeros((count, 3))
    targets = np.array(
        [route[0] if len(route) else goal
         for route, goal in zip(scenario.waypoints, scenario.goal_positions)]
    )
    active = np.ones(count, dtype=bool)

    plan = _build_plan(states, previous, targets, active, scenario, params, bounds)
    if plan is None:
        return {"plan_valid": False, "outcome": "plan_unavailable"}

    executor = FiniteHorizonBackupExecutor(plan, params, bounds)
    steps = plan.horizon_steps + int(CONTROLLER["mission_prefix_steps"])

    lost_command_step = None
    faults_seen = 0
    faults_absorbed = 0
    replans_succeeded = 0
    terminal_samples = 0

    for step in range(steps):
        fault = schedule.at(step)
        if fault is not None:
            # One fault, one meaning: at this replanning point no freshly
            # certified plan is available. The earlier three-way taxonomy is
            # gone because all three labels reached this same branch.
            attempt_succeeds = fault == "none"
            if attempt_succeeds:
                replacement = _build_plan(
                    states, previous, targets, active, scenario, params, bounds
                )
                if replacement is not None:
                    executor = FiniteHorizonBackupExecutor(
                        replacement, params, bounds
                    )
                    replans_succeeded += 1
                else:
                    attempt_succeeds = False
            if not attempt_succeeds:
                faults_seen += 1
                if carries_suffix:
                    # The retained suffix is still executable: the failed
                    # attempt costs progress, not the ability to act.
                    faults_absorbed += 1
                else:
                    # No suffix is carried across the replanning point, so no
                    # certified command exists for this sample.
                    lost_command_step = step
                    break

        try:
            command = executor.command(states, previous)
        except RuntimeError:
            lost_command_step = step
            break

        if executor.phase == "terminal":
            terminal_samples += 1

        for i in range(count):
            state = np.concatenate([states[i, :3], states[i, 3:]])
            states[i] = rk4_step(state, command[i], SAMPLE_PERIOD, params[i])
        previous = command
        executor.shift()

    executed = step + 1
    goal_distance = float(
        np.max(np.linalg.norm(states[:, :3] - scenario.goal_positions, axis=1))
    )
    record = {
        "plan_valid": True,
        "arm": arm,
        "steps_executed": executed,
        "plan_horizon": int(plan.horizon_steps),
        "lost_command_step": lost_command_step,
        "certified_command_fraction": (
            1.0 if lost_command_step is None else lost_command_step / max(1, steps)
        ),
        "planning_faults": faults_seen,
        "faults_absorbed": faults_absorbed,
        "replans_succeeded": replans_succeeded,
        "terminal_continuation_samples": terminal_samples,
        "final_goal_distance_m": goal_distance,
        "schedule": schedule.as_dict(),
    }
    record["outcome"] = classify(record)
    return record


def validate() -> dict:
    specs = cases()
    return {
        "protocol": "wp2_retention_faults_v1",
        "design": (
            "Two arms differing in exactly one property -- whether a certified "
            "suffix is carried across a replanning point -- run on identical "
            "scenarios under an identical, deterministic, replayed fault "
            "schedule."
        ),
        "arms": {name: entry["description"] for name, entry in ARMS.items()},
        "cases": [spec.as_dict() for spec in specs],
        "fault_rates": list(FAULT_RATES),
        "replanning_period_samples": REPLANNING_PERIOD,
        "expected_rows": len(specs) * len(FAULT_RATES) * len(ARMS),
        "interpretation_rules": [
            "A lost certified command is not a collision. It is the loss of the "
            "ability to continue under assurance, which is the quantity the "
            "architecture claims to protect.",
            "The zero-fault rate is a control: the two arms must be "
            "indistinguishable there. If they are not, the comparison is "
            "invalid and no other row may be read.",
            "The fault schedule is generated from the case seed and replayed "
            "identically in both arms, so it consults no clock and the "
            "comparison is reproducible.",
            "Schedules are nested across fault rates: raising the rate adds "
            "faults without relocating the existing ones, so the trend across "
            "rates is not confounded with fault placement.",
            "There is one fault kind. It means that no freshly certified plan "
            "is available at this replanning point. Skipped, late and "
            "infeasible attempts are the same event from the controller's "
            "point of view and are not modelled separately.",
        ],
    }


def execute(output: Path) -> dict:
    runtime = load_runtime()
    bounds = bounds_from(runtime, UNCERTAINTY)
    reference = validate()

    summary: dict = {
        "protocol": "wp2_retention_faults_v1",
        "status": "running",
        "provenance": provenance_stamp(
            tier=TIER,
            campaign=CAMPAIGN,
            configuration={
                "controller": CONTROLLER,
                "uncertainty": UNCERTAINTY,
                "fault_rates": list(FAULT_RATES),
                "replanning_period": REPLANNING_PERIOD,
                "blocks": [list(map(str, block)) for block in BLOCKS],
            },
            seed_domain=SEED_DOMAIN,
            notes="Isolates retention of a certified continuation under "
                  "controlled planning faults.",
        ),
        "design": reference["design"],
        "arms": reference["arms"],
        "fault_rates": list(FAULT_RATES),
        "interpretation_rules": reference["interpretation_rules"],
        "rows": [],
    }
    summary_path = output / "summary.json"
    write_json_guarded(summary_path, summary)

    specs = cases()
    total = len(specs) * len(FAULT_RATES) * len(ARMS)
    index = 0
    started = perf_counter()
    for spec in specs:
        try:
            scenario, params = build_case(
                runtime, spec, bounds,
                route_center_clearance=float(CONTROLLER["route_center_clearance_m"]),
                terminal_construction_slack=float(
                    CONTROLLER["terminal_construction_slack_m"]
                ),
            )
        except Exception as error:
            for rate in FAULT_RATES:
                for arm in ARMS:
                    index += 1
                    summary["rows"].append({
                        "case_id": spec.case_id, "arm": arm,
                        "fault_rate": rate, "plan_valid": False,
                        "outcome": "plan_unavailable",
                        "detail": f"{type(error).__name__}: {error}",
                    })
            write_json_guarded(summary_path, summary)
            continue

        for rate in FAULT_RATES:
            # One schedule per (case, rate), replayed in both arms, and nested
            # across rates: the per-point draws come from the case seed alone,
            # so raising the rate only adds faults and never moves them.
            schedule = FaultSchedule.build(
                seed=spec.scenario_seed,
                horizon=int(CONTROLLER["maximum_steps"]),
                replanning_period=REPLANNING_PERIOD,
                fault_rate=rate,
            )
            for arm in ARMS:
                index += 1
                payload = {
                    "case_id": spec.case_id,
                    "agents": spec.agents,
                    "family": spec.family,
                    "scenario_seed": spec.scenario_seed,
                    "arm": arm,
                    "fault_rate": float(rate),
                }
                try:
                    payload.update(
                        run_case(spec, scenario, params, bounds, arm, schedule)
                    )
                except Exception as error:
                    payload.update(
                        plan_valid=False, outcome="plan_unavailable",
                        detail=f"{type(error).__name__}: {error}",
                    )
                summary["rows"].append(payload)
                write_json_guarded(summary_path, summary)
                print(
                    f"[{index:04d}/{total:04d}] {spec.case_id} r={rate:.2f} "
                    f"{arm:16s} {payload['outcome']:24s} "
                    f"({perf_counter() - started:.0f}s)",
                    flush=True,
                )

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
    arguments = parser.parse_args(argv)

    if arguments.validate:
        print(json.dumps(validate(), indent=2)[:3000])
        return 0
    execute(campaign_directory(TIER, CAMPAIGN))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
