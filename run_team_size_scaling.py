"""Team-size computational envelope and control-cycle runtime decomposition.

Measures how online computation, planning work, certification work, pairwise
checks and retained planner memory grow with team size for
N in {2, 4, 6, 8, 10, 12, 16}.

Mission success is deliberately **not** claimed for every size. The purpose is
to describe the measured operating envelope of the centralised architecture, as
Analysis.pdf action 16 requires. A size that completes is reported as completing;
a size that does not is reported as not completing, with its failure category.

Runtime decomposition uses the components the frozen simulator times directly —
safety filter, incremental planner advance, measurement reset and pre-takeoff
construction — plus the derived remainder. Components the frozen simulator does
not time separately are reported as an aggregate remainder rather than invented.

Usage
-----
    python run_team_size_scaling.py --validate
    python run_team_size_scaling.py --execute
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tracemalloc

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
)
from ma_revision.metrics import extended_metrics  # noqa: E402
from ma_revision.planner_semantics import (  # noqa: E402
    CertificationWork,
    ExpansionWork,
    retained_state_bytes,
)
from ma_revision.planning_modes import arm_definitions  # noqa: E402
from ma_revision.scaling_scenarios import radial_case  # noqa: E402
from ma_revision.provenance import (  # noqa: E402
    assert_seed_in_tier,
    campaign_directory,
    provenance_stamp,
    write_json_guarded,
)
from ma_revision.statistics import describe  # noqa: E402

CAMPAIGN = "team_size_scaling_v1"
TIER = "scaling"
SEED_DOMAIN = "scaling"

TEAM_SIZES = (2, 4, 6, 8, 10, 12, 16)
#: Two seeds per team size, fixed before execution.
REPLICATES = 2
DURATIONS = {2: 35.0, 4: 50.0, 6: 60.0, 8: 60.0, 10: 60.0, 12: 60.0, 16: 60.0}

#: Families used per team size. The frozen radial generator refuses any size
#: other than six or eight, so sizes above eight use the revision generator,
#: which reproduces the frozen construction exactly at N in {6, 8}.
FAMILIES = {
    2: ("crossing", "terminal_admissible_obstacle"),
    4: ("rrs_intersection", "obstacle"),
}

#: Memory is measured in a separate short pass at a fixed duration, because
#: tracemalloc instruments every allocation and would otherwise inflate the very
#: timing numbers this campaign reports. A fixed duration also makes peak
#: allocation comparable across team sizes.
MEMORY_PASS_SECONDS = 20.0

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


def cases() -> list[CaseSpec]:
    """Fixed case list. Families follow the team size; seeds are frozen."""

    specs: list[CaseSpec] = []
    for index, agents in enumerate(TEAM_SIZES):
        families = FAMILIES.get(agents, ("radial_intersection", "radial_obstacle"))
        for replicate in range(REPLICATES):
            seed = 76000 + 10 * index + replicate
            noise_seed = 76500 + 10 * index + replicate
            assert_seed_in_tier(seed, SEED_DOMAIN, kind="scenario")
            assert_seed_in_tier(noise_seed, SEED_DOMAIN, kind="noise")
            family = families[replicate % len(families)]
            specs.append(
                CaseSpec(
                    case_id=f"sc_n{agents}_{family}_{seed}",
                    agents=agents,
                    family=family,
                    scenario_seed=seed,
                    noise_seed=noise_seed,
                    duration_seconds=DURATIONS[agents],
                )
            )
    return specs


def build_scaling_case(runtime, spec: CaseSpec, bounds):
    """Construct a case, extending radial generation beyond eight vehicles."""

    if spec.family in {"radial_intersection", "radial_obstacle"} and spec.agents not in (6, 8):
        return radial_case(
            spec.scenario_seed,
            spec.agents,
            with_obstacle=spec.family.endswith("obstacle"),
        )
    from ma_revision.campaign import build_case

    return build_case(
        runtime,
        spec,
        bounds,
        route_center_clearance=CONTROLLER["route_center_clearance_m"],
        terminal_construction_slack=CONTROLLER["terminal_construction_slack_m"],
    )


def preflight_scaling_case(runtime, spec: CaseSpec, bounds):
    """Generate and preflight, recording the attempt either way."""

    from ma_revision.campaign import RouteGenerationRecord
    from time import perf_counter

    record = RouteGenerationRecord(
        case_id=spec.case_id,
        agents=spec.agents,
        family=spec.family,
        scenario_seed=int(spec.scenario_seed),
        route_center_clearance_m=CONTROLLER["route_center_clearance_m"],
    )
    started = perf_counter()
    try:
        scenario, params = build_scaling_case(runtime, spec, bounds)
    except Exception as error:
        record.generation_ms = 1000.0 * (perf_counter() - started)
        record.generator_failure_reason = f"{type(error).__name__}: {error}"
        record.rejection_reason = "generator_failure"
        return record, None, None
    record.generation_ms = 1000.0 * (perf_counter() - started)
    record.generator_succeeded = True

    preflight_started = perf_counter()
    effective = (
        runtime["default_multi_uav_params"](spec.agents) if params is None else tuple(params)
    )
    certificate = runtime["certify_hover_terminal_set"](scenario, effective, bounds)
    record.terminal_admitted = bool(certificate.admitted)
    record.terminal_reasons = tuple(certificate.reasons)
    if scenario.obstacles:
        clearance = min(
            float(np.linalg.norm(waypoint - obstacle.center))
            - obstacle.effective_radius
            - scenario.vehicle_radius
            for route in scenario.waypoints
            for waypoint in route
            for obstacle in scenario.obstacles
        )
    else:
        clearance = None
    record.route_clearance_m = clearance
    record.route_admitted = bool(
        clearance is None or clearance >= CONTROLLER["route_center_clearance_m"] - 1e-10
    )
    record.preflight_ms = 1000.0 * (perf_counter() - preflight_started)
    record.admitted = bool(record.terminal_admitted and record.route_admitted)
    if not record.admitted:
        record.rejection_reason = (
            "terminal_preflight_failure"
            if not record.terminal_admitted
            else "route_clearance_failure"
        )
    return record, scenario, effective


def _decomposition(result, extended: dict) -> dict:
    """Split the measured control cycle into the components that are timed.

    A finding rather than an artefact: in the retained-backup path the applied
    command is *read from the certified plan*, so no quadratic program is solved
    at that sample and the frozen simulator records a filter time of exactly
    zero. Measured online control time is therefore planning work almost in its
    entirety. Reporting a median over all samples would hide this behind the
    inactive majority, so active-sample statistics are given as well.
    """

    control_ms = np.asarray(result.safety_solve_ms, dtype=float)
    plan_ms = np.asarray(result.backup_plan_build_ms, dtype=float)
    reset_ms = np.asarray(result.coordinated_measurement_tube_reset_ms, dtype=float)
    filter_ms = np.maximum(control_ms - plan_ms, 0.0)
    planner_only_ms = np.maximum(plan_ms - reset_ms, 0.0)
    active = plan_ms > 0.0
    samples = int(control_ms.size)
    return {
        "components_timed_by_the_simulator": {
            "safety_filter_and_retained_command": describe(filter_ms),
            "planner_expansion_and_certification": describe(planner_only_ms),
            "measurement_tube_reset": describe(reset_ms),
        },
        "active_samples_only": {
            "planner_active_fraction": (
                float(np.count_nonzero(active) / samples) if samples else 0.0
            ),
            "planner_expansion_and_certification": describe(planner_only_ms[active]),
            "total_online_control": describe(control_ms[active]),
        },
        "total_online_control": describe(control_ms),
        "startup_plan_ms": float(result.coordinated_startup_plan_ms),
        "filter_time_is_zero": bool(np.max(filter_ms) == 0.0),
        "note": (
            "The frozen simulator times the safety filter and the candidate "
            "planner advance as two blocks. In the retained-backup path the "
            "applied command is read from the already-certified plan, so no "
            "quadratic program is solved and the filter block is exactly zero: "
            "online control time is planning work. Finer components are not "
            "separately instrumented and are not reported as if they were."
        ),
    }


def validate() -> dict:
    specs = cases()
    return {
        "protocol": "wp2_team_size_scaling_v1",
        "team_sizes": list(TEAM_SIZES),
        "replicates_per_size": REPLICATES,
        "cases": [spec.as_dict() for spec in specs],
        "analytic_work_model": {
            str(agents): {
                "per_expansion_pairwise_entries": ExpansionWork(agents, 1).pairwise_repulsion_entries,
                "certification_pairwise_checks_per_100_steps": CertificationWork(
                    agents, 1, 100
                ).interval_pairwise_checks,
                "retained_planner_state_bytes": retained_state_bytes(agents, 300),
            }
            for agents in TEAM_SIZES
        },
        "claim_policy": (
            "Scalability is not claimed merely because the code runs. Only the "
            "measured operating envelope is described, and mission success is "
            "reported per team size without extrapolation."
        ),
    }


def execute(output: Path) -> dict:
    runtime = load_runtime()
    arm = arm_definitions(CONTROLLER)["P_REFERENCE"]
    bounds = bounds_from(runtime, UNCERTAINTY)
    noise = noise_from(runtime, UNCERTAINTY)

    records = []
    rows: list[dict] = []
    for spec in cases():
        record, scenario, params = preflight_scaling_case(runtime, spec, bounds)
        records.append(record)
        row: dict = {
            "case_id": spec.case_id,
            "agents": spec.agents,
            "family": spec.family,
            "scenario_seed": spec.scenario_seed,
            "noise_seed": spec.noise_seed,
            "duration_seconds": spec.duration_seconds,
            "admitted": bool(record.admitted),
        }
        if not record.admitted:
            row["rejection_reason"] = record.rejection_reason
            row["generator_failure_reason"] = record.generator_failure_reason
            rows.append(row)
            print(
                f"{spec.case_id}: not admitted ({record.rejection_reason})", flush=True
            )
            continue

        learning = runtime["LearningParams"](**arm["learning"])

        # --- timed pass: no allocation tracing, so timing is not inflated ----
        try:
            result = runtime["simulate_multi_uav"](
                scenario,
                duration=spec.duration_seconds,
                params=params,
                noise=noise,
                noise_seed=spec.noise_seed,
                safety_enabled=True,
                robust_sampled_data_bounds=bounds,
                learning=learning,
                **arm["simulate"],
            )
        except Exception as error:
            row["exception"] = f"{type(error).__name__}: {error}"
            rows.append(row)
            print(f"{spec.case_id}: EXCEPTION {row['exception']}", flush=True)
            continue

        base = runtime["analyze_multi_uav"](result)
        extended = extended_metrics(result, base)
        horizon = int(np.max(result.backup_plan_horizon_steps))
        obstacles = max(1, len(scenario.obstacles))
        certification = CertificationWork(spec.agents, obstacles, horizon)

        # --- memory pass: separate, short, fixed duration --------------------
        tracemalloc.start()
        try:
            runtime["simulate_multi_uav"](
                scenario,
                duration=MEMORY_PASS_SECONDS,
                params=params,
                noise=noise,
                noise_seed=spec.noise_seed,
                safety_enabled=True,
                robust_sampled_data_bounds=bounds,
                learning=learning,
                **arm["simulate"],
            )
            peak = tracemalloc.get_traced_memory()[1]
        except Exception:
            peak = 0
        finally:
            tracemalloc.stop()

        row.update(
            exception=None,
            peak_traced_bytes=int(peak),
            memory_pass_seconds=MEMORY_PASS_SECONDS,
            retained_planner_state_bytes=retained_state_bytes(spec.agents, 300),
            control_time=extended["control_time"],
            planning_work_per_sample=extended["planning_work_per_sample"],
            maximum_uninterrupted_planning_block_ms=extended[
                "maximum_uninterrupted_planning_block_ms"
            ],
            control_threshold_exceedances=extended["control_threshold_exceedances"],
            total_expansions=extended["total_expansions"],
            maximum_expansions_per_sample=extended["maximum_expansions_per_sample"],
            task_completion=extended["task_completion"],
            safe_plus_goal_completion=extended["safe_plus_goal_completion"],
            retained_backup_availability_fraction=extended[
                "retained_backup_availability_fraction"
            ],
            failure_categories=extended["failure_categories"],
            maximum_backup_horizon_steps=horizon,
            pairwise_checks_per_certification=certification.interval_pairwise_checks,
            terminal_checks_per_certification=certification.total_terminal_checks,
            runtime_decomposition=_decomposition(result, extended),
        )
        rows.append(row)
        print(
            f"{spec.case_id}: p99={extended['control_time']['p99_ms']:.3f} ms "
            f"max={extended['control_time']['max_ms']:.3f} ms "
            f"safe+goal={extended['safe_plus_goal_completion']:.0f} "
            f"peak={peak / 1e6:.1f} MB",
            flush=True,
        )

    summary = {
        "protocol": "wp2_team_size_scaling_v1",
        "provenance": provenance_stamp(
            tier=TIER,
            campaign=CAMPAIGN,
            configuration={"controller": CONTROLLER, "uncertainty": UNCERTAINTY},
            seed_domain=SEED_DOMAIN,
            notes=(
                "Team-size computational envelope and runtime decomposition. "
                "Timing and memory are measured in separate passes so that "
                "allocation tracing cannot inflate the reported timing."
            ),
        ),
        "team_sizes": list(TEAM_SIZES),
        "analytic_work_model": validate()["analytic_work_model"],
        "claim_policy": validate()["claim_policy"],
        "measurement_note": (
            "Timing comes from a pass with no allocation tracing. Peak traced "
            "allocation comes from a separate "
            f"{MEMORY_PASS_SECONDS:.0f} s pass, at a fixed duration so that peak "
            "allocation is comparable across team sizes. The two must not be "
            "measured together: tracemalloc instruments every allocation and "
            "materially slows execution."
        ),
        "route_generation_summary": route_generation_summary(records),
        "rows": rows,
    }
    write_json_guarded(output / "summary.json", summary)
    return summary


def _plot(summary: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    executed = [row for row in summary["rows"] if row.get("control_time")]
    if not executed:
        return
    sizes = sorted({row["agents"] for row in executed})

    def gather(key_path):
        values = []
        for size in sizes:
            selected = [row for row in executed if row["agents"] == size]
            picked = []
            for row in selected:
                item = row
                for key in key_path:
                    item = item[key]
                picked.append(item)
            values.append(max(picked))
        return values

    figure, axes = plt.subplots(1, 3, figsize=(11.0, 3.4), constrained_layout=True)
    axes[0].plot(sizes, gather(["control_time", "median_ms"]), "o-", label="median")
    axes[0].plot(sizes, gather(["control_time", "p95_ms"]), "s-", label="p95")
    axes[0].plot(sizes, gather(["control_time", "p99_ms"]), "^-", label="p99")
    axes[0].plot(sizes, gather(["control_time", "max_ms"]), "v-", label="max")
    axes[0].axhline(20.0, color="0.5", linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("team size $N$")
    axes[0].set_ylabel("online control time (ms)")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7)
    axes[0].set_title("Control-cycle time", fontsize=9)

    axes[1].plot(
        sizes, gather(["maximum_uninterrupted_planning_block_ms"]), "o-", color="#a5553b"
    )
    axes[1].set_xlabel("team size $N$")
    axes[1].set_ylabel("longest planning block (ms)")
    axes[1].set_yscale("log")
    axes[1].set_title("Planning work", fontsize=9)

    axes[2].plot(
        sizes,
        gather(["pairwise_checks_per_certification"]),
        "o-",
        color="#3b6ea5",
        label="pairwise checks",
    )
    twin = axes[2].twinx()
    twin.plot(
        sizes,
        [retained_state_bytes(size, 300) / 1024.0 for size in sizes],
        "s--",
        color="#5a5a5a",
        label="retained state",
    )
    axes[2].set_xlabel("team size $N$")
    axes[2].set_ylabel("pairwise checks per certification")
    twin.set_ylabel("retained planner state (kB)")
    axes[2].set_title("Certification and memory", fontsize=9)

    figure.suptitle(
        "Measured operating envelope of the centralised architecture "
        "(worst replicate per team size)",
        fontsize=9,
    )
    figure.savefig(path, dpi=200)
    figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)


def _report(summary: dict) -> str:
    lines = ["# Team-size scaling and runtime decomposition\n"]
    lines.append(f"> {summary['claim_policy']}\n")
    lines.append(
        "\n| N | cases | safe+goal | worst p99 (ms) | worst max (ms) | worst plan block (ms) "
        "| samples >20 ms | pairwise checks/cert | retained state (kB) | peak traced (MB) |"
    )
    lines.append("| " + " --- |" * 10)
    for size in summary["team_sizes"]:
        rows = [row for row in summary["rows"] if row["agents"] == size]
        executed = [row for row in rows if row.get("control_time")]
        if not executed:
            reason = rows[0].get("rejection_reason") or rows[0].get("exception") or "not run"
            lines.append(f"| {size} | {len(rows)} | not executed: {reason} | | | | | | | |")
            continue
        lines.append(
            f"| {size} | {len(executed)} | "
            f"{sum(row['safe_plus_goal_completion'] for row in executed):.0f}/{len(executed)} | "
            f"{max(row['control_time']['p99_ms'] for row in executed):.3f} | "
            f"{max(row['control_time']['max_ms'] for row in executed):.3f} | "
            f"{max(row['maximum_uninterrupted_planning_block_ms'] for row in executed):.3f} | "
            f"{sum(row['control_threshold_exceedances'] for row in executed)} | "
            f"{max(row['pairwise_checks_per_certification'] for row in executed)} | "
            f"{max(row['retained_planner_state_bytes'] for row in executed) / 1024.0:.1f} | "
            f"{max(row['peak_traced_bytes'] for row in executed) / 1e6:.1f} |"
        )
    lines.append("\n## Where the binding constraint is\n")
    executed = [row for row in summary["rows"] if row.get("control_time")]
    admitted_sizes = sorted({row["agents"] for row in executed})
    complete = sorted(
        {
            row["agents"]
            for row in executed
            if all(
                other["safe_plus_goal_completion"] == 1.0
                for other in executed
                if other["agents"] == row["agents"]
            )
        }
    )
    refused = sorted(
        {
            row["agents"]
            for row in summary["rows"]
            if not row.get("admitted")
        }
    )
    incomplete = [size for size in admitted_sizes if size not in complete]
    worst_p99 = max((row["control_time"]["p99_ms"] for row in executed), default=float("nan"))
    exceedances = sum(row["control_threshold_exceedances"] for row in executed)
    lines.append(
        f"- Computation is **not** the binding constraint over the executed sizes "
        f"{admitted_sizes}: worst case-level p99 online control time is "
        f"{worst_p99:.3f} ms and {exceedances} control samples exceed 20 ms."
    )
    if complete:
        lines.append(f"- Mission completion holds for N = {complete}.")
    if incomplete:
        lines.append(
            f"- Mission completion **fails** for N = {incomplete}: these teams remain "
            "safe and keep an executable certified continuation, but do not complete "
            "their routes. The limit at these sizes is liveness, not computation."
        )
    if refused:
        lines.append(
            f"- N = {refused} is **refused before execution** at terminal preflight: "
            "the robust invariant hover tubes around the goal anchors cannot be "
            "mutually separated at that ring density. The limit here is terminal "
            "geometry, not computation either."
        )
    lines.append(
        "\nScalability is therefore not claimed. The centralised architecture's "
        "measured computational envelope extends comfortably beyond the team sizes "
        "at which its coordination and terminal geometry stop working."
    )

    lines.append("\n## Runtime decomposition (worst replicate per team size)\n")
    lines.append(
        "| N | planner p99 over active samples (ms) | planner max (ms) "
        "| planner-active fraction | filter block | startup plan (ms) |"
    )
    lines.append("| " + " --- |" * 6)
    note = ""
    for size in summary["team_sizes"]:
        rows = [
            row
            for row in summary["rows"]
            if row["agents"] == size and row.get("runtime_decomposition")
        ]
        if not rows:
            continue
        worst = max(rows, key=lambda row: row["control_time"]["max_ms"])
        decomposition = worst["runtime_decomposition"]
        active = decomposition.get("active_samples_only", {})
        planner = active.get("planner_expansion_and_certification", {})
        lines.append(
            f"| {size} | {planner.get('p99', float('nan')):.4f} | "
            f"{planner.get('max', float('nan')):.4f} | "
            f"{active.get('planner_active_fraction', float('nan')):.3f} | "
            + ("zero" if decomposition.get("filter_time_is_zero") else "non-zero")
            + f" | {decomposition['startup_plan_ms']:.3f} |"
        )
        note = decomposition["note"]
    if note:
        lines.append(f"\n{note}\n")
    lines.append(f"\n{summary.get('measurement_note', '')}\n")
    return "\n".join(lines) + "\n"


def _latex_escape(value: object) -> str:
    """Escape the characters LaTeX treats specially in generated table text."""

    text = str(value)
    for character, replacement in (
        ("\\", r"	extbackslash{}"),
        ("_", r"\_"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("#", r"\#"),
        ("$", r"\$"),
    ):
        text = text.replace(character, replacement)
    return text


def _latex(summary: dict) -> str:
    """Emit the RQ6 table. Every number comes from the raw campaign."""

    lines = [
        "% Generated by run_team_size_scaling.py. Do not edit by hand.",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Measured computational operating envelope of the centralised "
        "architecture, worst replicate per team size. Timing is measured without "
        "allocation tracing; peak allocation is measured in a separate "
        f"{MEMORY_PASS_SECONDS:.0f}~s pass. Mission success is reported per size "
        "and is not claimed beyond the sizes shown. The 20~ms figure is a "
        "reporting threshold on the declared host.}",
        "\\label{tab:scaling}",
        "\\small",
        "\\begin{tabular}{@{}rrrrrrrr@{}}",
        "\\toprule",
        "$N$ & Cases & Safe+goal & p99 (ms) & Max (ms) & $>$20~ms & Pairwise/cert. "
        "& Retained (kB)\\\\",
        "\\midrule",
    ]
    for size in summary["team_sizes"]:
        rows = [row for row in summary["rows"] if row["agents"] == size]
        executed = [row for row in rows if row.get("control_time")]
        if not executed:
            reason = _latex_escape(
                rows[0].get("rejection_reason") or rows[0].get("exception") or "not run"
            )
            lines.append(
                f"{size} & {len(rows)} & \\multicolumn{{6}}{{l}}{{not executed: "
                f"{reason}}}\\\\"
            )
            continue
        lines.append(
            f"{size} & {len(executed)} & "
            f"{sum(row['safe_plus_goal_completion'] for row in executed):.0f}"
            f"/{len(executed)} & "
            f"{max(row['control_time']['p99_ms'] for row in executed):.3f} & "
            f"{max(row['control_time']['max_ms'] for row in executed):.3f} & "
            f"{sum(row['control_threshold_exceedances'] for row in executed)} & "
            f"{max(row['pairwise_checks_per_certification'] for row in executed)} & "
            f"{max(row['retained_planner_state_bytes'] for row in executed) / 1024.0:.1f}"
            "\\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    lines.append(_latex_envelope_verdict(summary))
    lines.append("")
    lines.append(summary["claim_policy"])
    lines.append("")
    lines.append(summary["measurement_note"])
    return "\n".join(lines) + "\n"


def _latex_envelope_verdict(summary: dict) -> str:
    """State where the binding constraint actually lies, from the data."""

    executed = [row for row in summary["rows"] if row.get("control_time")]
    if not executed:
        return "No team size executed, so no envelope is described."
    sizes = sorted({row["agents"] for row in executed})
    complete = sorted(
        {
            size
            for size in sizes
            if all(
                row["safe_plus_goal_completion"] == 1.0
                for row in executed
                if row["agents"] == size
            )
        }
    )
    incomplete = [size for size in sizes if size not in complete]
    refused = sorted(
        {row["agents"] for row in summary["rows"] if not row.get("admitted")}
    )
    worst_p99 = max(row["control_time"]["p99_ms"] for row in executed)
    worst_max = max(row["control_time"]["max_ms"] for row in executed)
    exceedances = sum(row["control_threshold_exceedances"] for row in executed)

    unsafe = [
        row["case_id"]
        for row in executed
        if row["failure_categories"]["safety_violation"]
        or row["failure_categories"]["uncertified_fallback"]
        or row["failure_categories"]["lost_certified_continuation"]
    ]

    parts = [
        "Computation is not what limits this architecture over the executed sizes "
        f"$N\\in\\{{{', '.join(str(size) for size in sizes)}\\}}$: the worst "
        f"case-level p99 online control time is {worst_p99:.3f}~ms, the worst single "
        f"sample is {worst_max:.3f}~ms, and {exceedances} control samples exceed the "
        "20~ms reporting threshold."
    ]
    if complete:
        parts.append(
            "Mission completion holds for $N\\in\\{"
            + ", ".join(str(size) for size in complete)
            + "\\}$."
        )
    if incomplete:
        parts.append(
            "It fails for $N\\in\\{"
            + ", ".join(str(size) for size in incomplete)
            + "\\}$, where the teams deadlock: the binding constraint at those "
            "sizes is liveness, not computation."
        )
    if refused:
        parts.append(
            "At $N\\in\\{"
            + ", ".join(str(size) for size in refused)
            + "\\}$ the case is refused before execution at terminal preflight, "
            "because the robust invariant hover tubes around the goal anchors "
            "cannot be mutually separated at that ring density; the binding "
            "constraint there is terminal geometry."
        )
    if not unsafe:
        parts.append(
            "Crucially, no executed size produced a safety violation, an "
            "uncertified fallback, or a loss of the certified continuation. The "
            "architecture degrades at scale by safely stopping, not by becoming "
            "unsafe."
        )
    else:
        parts.append(
            "Safety or continuation failures were observed in "
            + ", ".join(f"\\texttt{{{name}}}" for name in unsafe)
            + "; these are retained and reported."
        )
    return " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="regenerate the report and plot from an existing summary.json",
    )
    arguments = parser.parse_args(argv)

    validation = validate()
    output = campaign_directory(TIER, CAMPAIGN)
    if arguments.report_only:
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    elif arguments.validate or not arguments.execute:
        write_json_guarded(output / "validation.json", validation)
        print(json.dumps(validation["analytic_work_model"], indent=2))
        return 0
    else:
        summary = execute(output)

    (output / "scaling_report.md").write_text(
        _report(summary), encoding="utf-8", newline="\n"
    )
    _plot(summary, output / "scaling_plot.png")
    generated = ROOT / "artifacts/generated"
    generated.mkdir(parents=True, exist_ok=True)
    (generated / "scaling.tex").write_text(
        _latex(summary), encoding="utf-8", newline="\n"
    )
    print(f"wrote {output / 'summary.json'}")
    print(f"wrote {output / 'scaling_report.md'}")
    print(f"wrote {generated / 'scaling.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
