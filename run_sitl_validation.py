"""6-DoF multirotor SITL validation and perturbation sweeps (roadmap RM08/RM09).

Research question. The certificate is written in acceleration-command
coordinates. Does the guarantee survive when the plant is a rigid-body
multirotor that must tilt before it can accelerate laterally, and when the loop
is perturbed by observation delay, command lag or plant/certificate mismatch?

Design. The frozen supervisory controller is used unmodified: the certified plan
is built by the frozen builders and executed by the frozen
``FiniteHorizonBackupExecutor``. Only the plant changes. The harness owns its
control loop, so delay, lag and mismatch are parameters here rather than edits
to ``src/ma_isrl``, which is hash-frozen.

Two reference trajectories are produced for every case from the *same* command
sequence: the double integrator the certificate assumes, and the 6-DoF airframe.
Reporting them side by side is what makes the tracking error attributable.

Conditions
----------
``nominal``      6-DoF plant, no perturbation. Isolates the airframe.
``delay``        observation delay, in whole control samples.
``lag``          first-order command lag.
``mass``         plant mass differs from the mass the controller assumes.
``thrust``       realised thrust differs from commanded thrust.

Usage
-----
    python run_sitl_validation.py --validate
    python run_sitl_validation.py --execute
"""

from __future__ import annotations

import argparse
from collections import deque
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
from ma_revision.sitl import (  # noqa: E402
    DIVERGENCE_TILT_RAD,
    MultirotorParams,
    Perturbation,
    VehicleState,
    classify,
    reference_acceleration,
    step_vehicle,
)

CAMPAIGN = "sitl_validation_v1"
TIER = "validation"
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

#: Fixed before execution: 2-8 UAVs, both families, four seeds each.
BLOCKS = (
    (2, "crossing", 77430),
    (2, "terminal_admissible_obstacle", 77434),
    (4, "rrs_intersection", 77438),
    (4, "obstacle", 77442),
    (6, "radial_intersection", 77446),
    (6, "radial_obstacle", 77450),
    (8, "radial_intersection", 77454),
    (8, "radial_obstacle", 77458),
)
SEEDS_PER_BLOCK = 4

#: Perturbation sweep, fixed before execution. Each varies one factor from the
#: nominal 6-DoF condition so its effect is attributable.
#: RM08 asks what a 6-DoF airframe does to the certified abstraction; RM09 asks
#: how much delay, lag and mismatch the certificate itself tolerates. They are
#: different questions and are answered on different plants, because every 6-DoF
#: run leaves the certified tube within a few samples -- which would make a
#: perturbation sweep on that plant uninformative rather than sensitive.
CONDITIONS: tuple[tuple[str, str, Perturbation], ...] = (
    # RM08: the airframe, with nothing else perturbed.
    ("sixdof_nominal", "sixdof", Perturbation()),
    # RM09: the certified plant, one perturbation at a time.
    ("di_nominal", "double_integrator", Perturbation()),
    ("di_delay_1", "double_integrator", Perturbation(observation_delay_samples=1)),
    ("di_delay_2", "double_integrator", Perturbation(observation_delay_samples=2)),
    ("di_delay_4", "double_integrator", Perturbation(observation_delay_samples=4)),
    ("di_lag_20ms", "double_integrator", Perturbation(command_lag_seconds=0.020)),
    ("di_lag_50ms", "double_integrator", Perturbation(command_lag_seconds=0.050)),
    ("di_mass_p10", "double_integrator", Perturbation(mass_scale=1.10)),
    ("di_thrust_m10", "double_integrator", Perturbation(thrust_scale=0.90)),
    ("di_drag_bias", "double_integrator", Perturbation(drag_bias=0.30)),
)


def cases() -> list[CaseSpec]:
    specs: list[CaseSpec] = []
    for agents, family, start in BLOCKS:
        for offset in range(SEEDS_PER_BLOCK):
            seed = start + offset
            noise_seed = 77700 + (seed - 77430)
            assert_seed_in_tier(seed, SEED_DOMAIN, kind="scenario")
            assert_seed_in_tier(noise_seed, SEED_DOMAIN, kind="noise")
            specs.append(
                CaseSpec(
                    case_id=f"sitl_n{agents}_{family}_{seed}",
                    agents=agents,
                    family=family,
                    scenario_seed=seed,
                    noise_seed=noise_seed,
                    duration_seconds=float(CONTROLLER["maximum_steps"]) * SAMPLE_PERIOD,
                )
            )
    return specs


# ---------------------------------------------------------------------------
# Safety margins measured on the *true* 6-DoF state
# ---------------------------------------------------------------------------


def _margins(positions: np.ndarray, scenario) -> tuple[float, float]:
    count = positions.shape[0]
    required = 2.0 * scenario.vehicle_radius + scenario.separation_margin
    pairwise = np.inf
    for i in range(count):
        for j in range(i + 1, count):
            pairwise = min(
                pairwise, float(np.linalg.norm(positions[i] - positions[j])) - required
            )
    obstacle = np.inf
    for sphere in scenario.obstacles:
        centre = np.asarray(sphere.center, dtype=float)
        clearance = sphere.effective_radius + scenario.vehicle_radius
        for i in range(count):
            obstacle = min(
                obstacle, float(np.linalg.norm(positions[i] - centre)) - clearance
            )
    if not np.isfinite(pairwise):
        pairwise = np.inf
    return pairwise, obstacle


def _perturbed_params(uav_params, perturbation: Perturbation):
    """Express a plant/certificate mismatch in double-integrator terms."""

    from dataclasses import replace as _replace

    scale = perturbation.thrust_scale / perturbation.mass_scale
    return _replace(
        uav_params,
        control_effectiveness=np.asarray(
            uav_params.control_effectiveness, dtype=float
        ) * scale,
        actual_drag=np.asarray(uav_params.actual_drag, dtype=float)
        + perturbation.drag_bias,
    )


# ---------------------------------------------------------------------------
# One SITL run
# ---------------------------------------------------------------------------


def run_case(runtime, spec: CaseSpec, scenario, params, bounds,
             perturbation: Perturbation, airframe: MultirotorParams,
             plant: str = "sixdof") -> dict:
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

    stopping = build_finite_horizon_backup_plan(
        states, previous, scenario, params, bounds,
        maximum_steps=int(CONTROLLER["maximum_steps"]),
    )
    if not stopping.valid:
        return {"plan_valid": False, "reason": stopping.reason}
    plan = build_coordinated_backup_plan(
        states, previous, stopping.action(0, states), targets, active,
        scenario, params, bounds,
        mission_prefix_steps=int(CONTROLLER["mission_prefix_steps"]),
        maximum_steps=int(CONTROLLER["maximum_steps"]),
        braking_gain=float(CONTROLLER["braking_gain"]),
        terminal_guidance_slack=float(CONTROLLER["terminal_guidance_slack_m"]),
    )
    if not plan.valid:
        return {"plan_valid": False, "reason": plan.reason}

    executor = FiniteHorizonBackupExecutor(plan, params, bounds)

    vehicles = [
        VehicleState.hovering(scenario.initial_positions[i], scenario.initial_velocities[i])
        for i in range(count)
    ]
    reference = states.copy()  # the double integrator the certificate assumes

    delay = int(perturbation.observation_delay_samples)
    history: deque = deque([states.copy()] * (delay + 1), maxlen=delay + 1)
    lag_state = np.zeros((count, 3))
    tube_exit_reason = None
    commanded_jerk: list[float] = []
    previous_reference = np.zeros((count, 3))

    steps = plan.horizon_steps + int(CONTROLLER["mission_prefix_steps"])
    tracking_error = []
    tilt = []
    saturation = []
    deviation = []
    pairwise_margin = np.inf
    obstacle_margin = np.inf
    reference_pairwise = np.inf
    reference_obstacle = np.inf

    tube_exit_step = None
    for step in range(steps):
        observed = history[0]
        try:
            command = executor.command(observed, previous)
        except RuntimeError as error:
            # The airframe has left the certified tube: no certified command
            # exists for this state. Recorded, not suppressed.
            tube_exit_step = step
            tube_exit_reason = str(error)
            break

        if perturbation.command_lag_seconds > 0.0:
            alpha = SAMPLE_PERIOD / (perturbation.command_lag_seconds + SAMPLE_PERIOD)
            lag_state = lag_state + alpha * (command - lag_state)
            applied = lag_state.copy()
        else:
            applied = command

        for i in range(count):
            desired = reference_acceleration(applied[i], vehicles[i].velocity, params[i])
            commanded_jerk.append(
                float(np.linalg.norm(desired - previous_reference[i])) / SAMPLE_PERIOD
            )
            previous_reference[i] = desired
            if plant == "sixdof":
                vehicles[i], achieved, diagnostics = step_vehicle(
                    vehicles[i], desired, SAMPLE_PERIOD, airframe, perturbation
                )
                tilt.append(diagnostics["peak_tilt_rad"])
                saturation.append(diagnostics["thrust_saturated_fraction"])
            else:
                # The certified plant, with mismatch expressed in its own terms:
                # a mass error scales control effectiveness, a thrust error
                # scales it too, and a drag bias is unmodelled damping.
                perturbed = _perturbed_params(params[i], perturbation)
                state = np.concatenate([vehicles[i].position, vehicles[i].velocity])
                start_velocity = state[3:].copy()
                state = rk4_step(state, applied[i], SAMPLE_PERIOD, perturbed)
                vehicles[i] = VehicleState.hovering(state[:3], state[3:])
                achieved = (state[3:] - start_velocity) / SAMPLE_PERIOD
                tilt.append(0.0)
                saturation.append(0.0)
            tracking_error.append(float(np.linalg.norm(achieved - desired)))
            # matched double-integrator reference driven by the same command
            reference[i] = rk4_step(
                reference[i], applied[i], SAMPLE_PERIOD, params[i]
            )

        positions = np.array([v.position for v in vehicles])
        velocities = np.array([v.velocity for v in vehicles])
        states = np.concatenate([positions, velocities], axis=1)
        history.append(states.copy())

        pair, obstacle = _margins(positions, scenario)
        pairwise_margin = min(pairwise_margin, pair)
        obstacle_margin = min(obstacle_margin, obstacle)
        pair_reference, obstacle_reference = _margins(reference[:, :3], scenario)
        reference_pairwise = min(reference_pairwise, pair_reference)
        reference_obstacle = min(reference_obstacle, obstacle_reference)
        deviation.append(
            float(np.max(np.linalg.norm(positions - reference[:, :3], axis=1)))
        )

        previous = applied
        executor.shift()
        if max(tilt[-count:]) >= DIVERGENCE_TILT_RAD:
            break

    if not tracking_error:
        return {"plan_valid": True, "tube_exit_step": 0,
                "tube_exit_reason": "no sample executed", "outcome": "tube_exit"}
    errors = np.asarray(tracking_error)
    record = {
        "plan_valid": True,
        "tube_exit_step": tube_exit_step,
        "tube_exit_reason": tube_exit_reason if tube_exit_step is not None else None,
        "steps": step + 1,
        "plan_horizon": int(plan.horizon_steps),
        "tracking_error_mean": float(errors.mean()),
        "tracking_error_p99": float(np.quantile(errors, 0.99)),
        "tracking_error_max": float(errors.max()),
        "plant": plant,
        "certified_process_bound": float(UNCERTAINTY["process_acceleration_inf_mps2"]),
        "commanded_jerk_max": float(max(commanded_jerk)) if commanded_jerk else 0.0,
        "commanded_jerk_mean": float(np.mean(commanded_jerk)) if commanded_jerk else 0.0,
        "required_process_bound": float(errors.max()),
        "samples_exceeding_process_bound": int(
            np.count_nonzero(errors > UNCERTAINTY["process_acceleration_inf_mps2"])
        ),
        "total_vehicle_samples": int(errors.size),
        "max_tilt_rad": float(max(tilt)),
        "thrust_saturated_fraction": float(np.mean(saturation)),
        "max_position_deviation_m": float(max(deviation)),
        "minimum_pairwise_separation_margin": float(pairwise_margin),
        "minimum_obstacle_margin": float(obstacle_margin),
        "reference_pairwise_separation_margin": float(reference_pairwise),
        "reference_obstacle_margin": float(reference_obstacle),
        "certified_pair_clearance": float(plan.minimum_pair_clearance),
        "certified_obstacle_clearance": float(plan.minimum_obstacle_clearance),
    }
    record["outcome"] = classify(record)
    return record


# ---------------------------------------------------------------------------
# Campaign
# ---------------------------------------------------------------------------


def validate() -> dict:
    specs = cases()
    return {
        "protocol": "wp2_sitl_validation_v1",
        "design": (
            "The frozen supervisory controller is executed unmodified against a "
            "rigid-body multirotor with a cascaded geometric tracking controller. "
            "Only the plant differs from the certified double integrator."
        ),
        "cases": [spec.as_dict() for spec in specs],
        "conditions": {name: {"plant": plant, **pert.as_dict()}
                       for name, plant, pert in CONDITIONS},
        "expected_rows": len(specs) * len(CONDITIONS),
        "airframe": {
            "mass_kg": MultirotorParams().mass,
            "inertia_kg_m2": list(MultirotorParams().inertia),
            "thrust_to_weight": MultirotorParams().thrust_to_weight,
            "inner_substeps_per_sample": MultirotorParams().substeps,
        },
        "claim_boundary": (
            "These results describe a software 6-DoF harness with a declared, "
            "unidentified airframe. They are not hardware validation and are not "
            "a validated model of any specific vehicle. They substitute a more "
            "demanding simulation for a less demanding one."
        ),
        "interpretation_rules": [
            "Tracking error is reported against the certificate's declared "
            "process-acceleration bound. If it exceeds that bound, the "
            "abstraction gap is reported as measured, not explained away.",
            "Airframe limitations (tilt divergence, thrust saturation) are "
            "reported as their own outcomes and never as certificate failures.",
            "The matched double-integrator reference is driven by the same "
            "command sequence, so any difference is attributable to the plant.",
        ],
    }


def execute(output: Path) -> dict:
    runtime = load_runtime()
    bounds = bounds_from(runtime, UNCERTAINTY)
    airframe = MultirotorParams()
    reference = validate()

    summary: dict = {
        "protocol": "wp2_sitl_validation_v1",
        "status": "running",
        "provenance": provenance_stamp(
            tier=TIER,
            campaign=CAMPAIGN,
            configuration={
                "controller": CONTROLLER,
                "uncertainty": UNCERTAINTY,
                "airframe": reference["airframe"],
                "conditions": reference["conditions"],
                "blocks": [list(map(str, block)) for block in BLOCKS],
            },
            seed_domain=SEED_DOMAIN,
            notes="6-DoF multirotor SITL with tracking-error accounting and "
                  "delay/lag/mismatch injection.",
        ),
        "design": reference["design"],
        "airframe": reference["airframe"],
        "conditions": reference["conditions"],
        "claim_boundary": reference["claim_boundary"],
        "interpretation_rules": reference["interpretation_rules"],
        "rows": [],
    }
    summary_path = output / "summary.json"
    write_json_guarded(summary_path, summary)

    specs = cases()
    total = len(specs) * len(CONDITIONS)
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
            for name, _plant, _pert in CONDITIONS:
                index += 1
                summary["rows"].append({
                    "case_id": spec.case_id, "agents": spec.agents,
                    "family": spec.family, "condition": name,
                    "contract_generated": False,
                    "detail": f"{type(error).__name__}: {error}",
                    "outcome": "plan_unavailable",
                })
            write_json_guarded(summary_path, summary)
            continue

        for name, plant, perturbation in CONDITIONS:
            index += 1
            payload = {
                "case_id": spec.case_id,
                "agents": spec.agents,
                "family": spec.family,
                "scenario_seed": spec.scenario_seed,
                "condition": name,
                "plant": plant,
                "perturbation_settings": perturbation.as_dict(),
                "contract_generated": True,
            }
            try:
                payload.update(
                    run_case(runtime, spec, scenario, params, bounds,
                             perturbation, airframe, plant=plant)
                )
            except Exception as error:
                payload.update(
                    plan_valid=False,
                    outcome="plan_unavailable",
                    detail=f"{type(error).__name__}: {error}",
                )
            payload.setdefault("outcome", "plan_unavailable")
            summary["rows"].append(payload)
            write_json_guarded(summary_path, summary)
            print(
                f"[{index:04d}/{total:04d}] {spec.case_id} {name:11s} "
                f"{payload['outcome']:20s} "
                f"err_max={payload.get('tracking_error_max', float('nan')):.3f} "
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
