"""Validate or execute the frozen replacement-required ablation.

Usage:
    python run_replacement_required.py --validate
    python run_replacement_required.py --execute

The campaign uses the dedicated ``replacement_ablation`` seed band and writes
only under ``experiments/ablations/replacement_required_v1``.  It never reads a
protected result to make a design decision and never writes a protected path.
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
    IncrementalCoordinatedHandoffBuilder,
    build_coordinated_backup_plan,
    build_finite_horizon_backup_plan,
)
from ma_isrl.single_uav import rk4_step  # noqa: E402
from ma_revision.campaign import bounds_from, load_runtime  # noqa: E402
from ma_revision.provenance import (  # noqa: E402
    assert_seed_in_tier,
    campaign_directory,
    provenance_stamp,
    repo_relative,
    write_json_guarded,
)
from ma_revision.replacement_required import (  # noqa: E402
    ARMS,
    build_staged_case,
    matched_retention_arms,
    replacement_is_aligned,
)

CAMPAIGN = "replacement_required_v1"
TIER = "ablations"
SEED_DOMAIN = "replacement_ablation"
CONFIG_PATH = (
    ROOT / "configs/ma_isrl/wp2_coordinated_backup/replacement_required_v1.json"
)


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def validate() -> dict:
    config = load_config()
    seeds = list(config["scenario_seeds"])
    noise = list(config["noise_seeds"])
    counts = list(config["agent_counts"])
    if not (len(seeds) == len(noise) == len(counts)):
        raise ValueError("scenario, noise and agent-count lists must match")
    if len(set(seeds)) != len(seeds) or len(set(noise)) != len(noise):
        raise ValueError("replacement-required seeds must be unique")
    for seed in seeds:
        assert_seed_in_tier(seed, SEED_DOMAIN, kind="scenario")
    for seed in noise:
        assert_seed_in_tier(seed, SEED_DOMAIN, kind="noise")
    if config["arms"] != ARMS:
        raise ValueError("frozen config and implementation arms disagree")
    if not matched_retention_arms():
        raise ValueError("the retained and solve-dependent arms are not matched")
    control = config["controller"]
    if not (
        0 < control["goal_release_step"]
        < control["handoff_step"]
        < control["later_unavailability_step"]
        < control["maximum_execution_steps"]
    ):
        raise ValueError("event order is invalid")
    output = campaign_directory(TIER, CAMPAIGN, create=False)
    return {
        "protocol": config["protocol"],
        "status": "valid",
        "configuration": repo_relative(CONFIG_PATH),
        "output": repo_relative(output),
        "cases": len(seeds),
        "rows": len(seeds) * len(ARMS),
        "matched_retention_arms": True,
        "event_order": [
            control["goal_release_step"],
            control["handoff_step"],
            control["later_unavailability_step"],
        ],
        "protected_paths_read_for_design": [],
        "protected_paths_written": [],
    }


def _build_initial_plan(case, bounds, control):
    scenario, params = case.scenario, case.params
    states = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    previous = np.zeros((case.agent_count, 3))
    stopping = build_finite_horizon_backup_plan(
        states,
        previous,
        scenario,
        params,
        bounds,
        maximum_steps=int(control["maximum_plan_steps"]),
    )
    if not stopping.valid:
        return states, previous, stopping
    active = np.ones(case.agent_count, dtype=bool)
    plan = build_coordinated_backup_plan(
        states,
        previous,
        stopping.action(0, states),
        case.intermediate_targets,
        active,
        scenario,
        params,
        bounds,
        mission_prefix_steps=int(control["initial_prefix_steps"]),
        maximum_steps=int(control["maximum_plan_steps"]),
        braking_gain=float(control["braking_gain"]),
        terminal_guidance_slack=float(control["terminal_guidance_slack_m"]),
    )
    return states, previous, plan


def run_arm(case, bounds, control: dict, arm: str) -> tuple[dict, list[dict]]:
    scenario, params = case.scenario, case.params
    states, previous, source = _build_initial_plan(case, bounds, control)
    if not source.valid:
        return {
            "arm": arm,
            "outcome": "initial_plan_unavailable",
            "detail": source.reason,
            "plan_valid": False,
        }, []

    goal_tolerance = float(control["goal_tolerance_m"])
    source_goal_distance = float(
        np.max(
            np.linalg.norm(
                source.center_states[-1, :, :3] - scenario.goal_positions,
                axis=1,
            )
        )
    )
    if source_goal_distance <= goal_tolerance:
        raise RuntimeError("initial plan already completes the released mission")

    executor = FiniteHorizonBackupExecutor(source, params, bounds)
    active = np.ones(case.agent_count, dtype=bool)
    builder = None
    installed = 0
    lost_step = None
    later_unavailability_absorbed = False
    minimum_pair_distance = np.inf
    maximum_action_ratio = 0.0
    maximum_slew_ratio = 0.0
    trace: list[dict] = []
    build_calls = 0
    candidate_aligned = False
    candidate_valid = False
    event = "initial_plan"

    limits = np.asarray([item.acceleration_limit for item in params])
    rate_steps = np.asarray(
        [item.acceleration_rate_limit * bounds.sample_period for item in params]
    )

    for step in range(int(control["maximum_execution_steps"])):
        event = "execute_retained"
        if step == int(control["goal_release_step"]):
            builder = IncrementalCoordinatedHandoffBuilder(
                source_plan=source,
                handoff_step=int(control["handoff_step"]),
                targets=scenario.goal_positions,
                active_agents=active,
                target_generation=1,
                scenario=scenario,
                params=params,
                bounds=bounds,
                mission_prefix_steps=int(control["replacement_prefix_steps"]),
                maximum_steps=int(control["maximum_plan_steps"]),
                expansion_quota=int(control["expansion_quota_per_sample"]),
                braking_gain=float(control["braking_gain"]),
                terminal_guidance_slack=float(
                    control["terminal_guidance_slack_m"]
                ),
            )
            event = "final_goal_released"

        if builder is not None and not builder.complete:
            builder.advance()
            build_calls += 1
            event = "candidate_construction"
        if builder is not None and builder.complete:
            candidate_valid = bool(builder.valid)
            candidate_aligned = bool(
                builder.handoff is not None
                and replacement_is_aligned(source, builder.handoff)
            )

        if executor.plan is source and executor.step_index == int(
            control["handoff_step"]
        ):
            if builder is None or not builder.complete:
                raise RuntimeError("candidate missed the frozen handoff")
            if ARMS[arm]["install_candidate"]:
                if not builder.try_install(
                    executor, scenario.goal_positions, active, 1
                ):
                    raise RuntimeError("valid aligned candidate was not installed")
                installed += 1
                event = "aligned_replacement_installed"
            else:
                event = "valid_replacement_withheld"

        if step == int(control["later_unavailability_step"]):
            if ARMS[arm]["carry_suffix_at_later_unavailability"]:
                later_unavailability_absorbed = True
                event = "later_unavailability_absorbed"
            else:
                lost_step = step
                event = "certified_command_lost"
                trace.append(
                    {
                        "step": step,
                        "time_s": step * bounds.sample_period,
                        "event": event,
                        "command_available": False,
                        "maximum_goal_distance_m": float(
                            np.max(
                                np.linalg.norm(
                                    states[:, :3] - scenario.goal_positions, axis=1
                                )
                            )
                        ),
                        "remaining_transit_steps": executor.remaining_transit_steps,
                        "candidate_expansions": (
                            builder.total_expansions if builder is not None else 0
                        ),
                    }
                )
                break

        command = executor.command(states, previous)
        maximum_action_ratio = max(
            maximum_action_ratio, float(np.max(np.abs(command) / limits))
        )
        maximum_slew_ratio = max(
            maximum_slew_ratio,
            float(np.max(np.abs(command - previous) / rate_steps)),
        )
        for first in range(case.agent_count):
            for second in range(first + 1, case.agent_count):
                minimum_pair_distance = min(
                    minimum_pair_distance,
                    float(np.linalg.norm(states[first, :3] - states[second, :3])),
                )
        for index in range(case.agent_count):
            states[index] = rk4_step(
                states[index], command[index], bounds.sample_period, params[index]
            )
        previous = command
        executor.shift()
        trace.append(
            {
                "step": step,
                "time_s": step * bounds.sample_period,
                "event": event,
                "command_available": True,
                "maximum_goal_distance_m": float(
                    np.max(
                        np.linalg.norm(
                            states[:, :3] - scenario.goal_positions, axis=1
                        )
                    )
                ),
                "remaining_transit_steps": executor.remaining_transit_steps,
                "candidate_expansions": (
                    builder.total_expansions if builder is not None else 0
                ),
            }
        )

    final_distance = float(
        np.max(np.linalg.norm(states[:, :3] - scenario.goal_positions, axis=1))
    )
    completed = bool(
        lost_step is None and installed > 0 and final_distance <= goal_tolerance
    )
    if lost_step is not None:
        outcome = "lost_certified_command"
    elif completed:
        outcome = "completed_released_mission"
    elif installed == 0:
        outcome = "safe_intermediate_hover"
    else:
        outcome = "replacement_installed_goal_not_reached"
    row = {
        "arm": arm,
        "plan_valid": True,
        "outcome": outcome,
        "completed_released_mission": completed,
        "installed_replacements": installed,
        "lost_command_step": lost_step,
        "later_unavailability_absorbed": later_unavailability_absorbed,
        "source_final_goal_distance_m": source_goal_distance,
        "final_goal_distance_m": final_distance,
        "goal_tolerance_m": goal_tolerance,
        "candidate_valid": candidate_valid,
        "candidate_aligned": candidate_aligned,
        "candidate_expansions": (
            builder.total_expansions if builder is not None else 0
        ),
        "candidate_build_calls": build_calls,
        "minimum_pairwise_distance_m": float(minimum_pair_distance),
        "required_pairwise_distance_m": float(scenario.minimum_separation),
        "maximum_action_limit_ratio": maximum_action_ratio,
        "maximum_slew_limit_ratio": maximum_slew_ratio,
        "steps_executed": len(trace),
    }
    return row, trace


def execute() -> dict:
    validation = validate()
    config = load_config()
    output = campaign_directory(TIER, CAMPAIGN)
    runtime = load_runtime()
    uncertainty = dict(config["uncertainty"])
    uncertainty["sample_period_seconds"] = config["sample_period_seconds"]
    bounds = bounds_from(runtime, uncertainty)
    summary = {
        "protocol": config["protocol"],
        "status": "running",
        "validation": validation,
        "provenance": provenance_stamp(
            tier=TIER,
            campaign=CAMPAIGN,
            configuration_path=CONFIG_PATH,
            seed_domain=SEED_DOMAIN,
            notes="Replacement-required staged mission; disjoint non-protected ablation.",
        ),
        "scientific_question": config["scientific_question"],
        "interpretation_rules": config["interpretation_rules"],
        "rows": [],
    }
    summary_path = output / "summary.json"
    write_json_guarded(summary_path, summary)
    started = perf_counter()
    for scenario_seed, noise_seed, count in zip(
        config["scenario_seeds"],
        config["noise_seeds"],
        config["agent_counts"],
    ):
        case = build_staged_case(scenario_seed, noise_seed, count)
        for arm in ARMS:
            row, trace = run_arm(case, bounds, config["controller"], arm)
            trace_path = output / f"{case.case_id}_{arm}_trace.json"
            write_json_guarded(trace_path, trace)
            row.update(
                {
                    "case_id": case.case_id,
                    "agents": count,
                    "scenario_seed": scenario_seed,
                    "noise_seed": noise_seed,
                    "trace": repo_relative(trace_path),
                }
            )
            summary["rows"].append(row)
            write_json_guarded(summary_path, summary)
    summary["status"] = "complete"
    summary["wall_seconds"] = perf_counter() - started
    write_json_guarded(summary_path, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--validate", action="store_true")
    group.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    result = validate() if args.validate else execute()
    print(json.dumps(result if args.validate else {
        "status": result["status"],
        "rows": len(result["rows"]),
        "output": repo_relative(campaign_directory(TIER, CAMPAIGN)),
        "wall_seconds": result.get("wall_seconds"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

