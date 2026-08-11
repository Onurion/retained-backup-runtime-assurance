"""Validate and, only with separate sign-off, execute the WP2 protected protocol.

Dry-run validation is deliberately independent of :mod:`ma_isrl`; it expands
only the frozen integer manifest and never constructs a protected scenario or
noise stream. Protected execution additionally requires a separate signed
authorization file bound to all frozen hashes.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Any


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_v1.json"
DEFAULT_HARDWARE = ROOT / "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_hardware_v1.json"
DEFAULT_OUTPUT = ROOT / "results/ma_isrl/wp2/manuscript_protected_v1"
IMPLEMENTATION_FILES = (
    "run_wp2_manuscript_protected.py",
    *tuple(
        str(path.relative_to(ROOT)).replace("\\", "/")
        for path in sorted((ROOT / "src/ma_isrl").glob("*.py"))
    ),
)


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    agents: int
    family: str
    scenario_seed: int | None
    noise_seed: int
    duration_seconds: float
    fixed: bool


@dataclass(frozen=True)
class RowSpec:
    case_id: str
    condition: str
    uncertainty_scale: float


def _strict(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_strict(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_json(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def implementation_hash() -> tuple[str, list[dict[str, str]]]:
    digest = hashlib.sha256()
    entries: list[dict[str, str]] = []
    for relative in IMPLEMENTATION_FILES:
        path = ROOT / relative
        raw = path.read_bytes()
        item_hash = hashlib.sha256(raw).hexdigest()
        entries.append({"path": relative, "sha256": item_hash})
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(raw)
        digest.update(b"\0")
    return digest.hexdigest(), entries


def _random_case_id(agents: int, family: str, seed: int) -> str:
    return f"r_n{agents}_{family}_{seed}"


def expand_cases(config: dict[str, Any]) -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    for block in config["randomized_blocks"]:
        agents = int(block["agents"])
        families = tuple(block["families_by_parity"])
        for seed in range(int(block["scenario_seed_start"]), int(block["scenario_seed_end"]) + 1):
            family = families[seed % 2]
            cases.append(
                CaseSpec(
                    case_id=_random_case_id(agents, family, seed),
                    agents=agents,
                    family=family,
                    scenario_seed=seed,
                    noise_seed=seed + int(block["noise_seed_offset"]),
                    duration_seconds=float(block["duration_seconds"]),
                    fixed=False,
                )
            )
    for item in config["fixed_cases"]:
        cases.append(
            CaseSpec(
                case_id=str(item["id"]),
                agents=int(item["agents"]),
                family=str(item["name"]),
                scenario_seed=(None if item["scenario_seed"] is None else int(item["scenario_seed"])),
                noise_seed=int(item["noise_seed"]),
                duration_seconds=float(item["duration_seconds"]),
                fixed=True,
            )
        )
    return cases


def _ablation_case_ids(ablation: dict[str, Any], cases: list[CaseSpec]) -> list[str]:
    by_id = {item.case_id: item for item in cases}
    selected: list[str] = []
    for selector in ablation.get("randomized_selectors", []):
        agents = int(selector["agents"])
        for seed in range(
            int(selector["scenario_seed_start"]),
            int(selector["scenario_seed_end"]) + 1,
            int(selector["step"]),
        ):
            matches = [
                item.case_id
                for item in cases
                if not item.fixed and item.agents == agents and item.scenario_seed == seed
            ]
            if len(matches) != 1:
                raise ValueError(f"selector does not identify one case: n={agents}, seed={seed}")
            selected.extend(matches)
    selected.extend(str(item) for item in ablation.get("fixed_case_ids", []))
    selected.extend(str(item) for item in ablation.get("case_ids", []))
    if any(item not in by_id for item in selected):
        raise ValueError(f"ablation {ablation['id']} references an unknown case")
    if len(selected) != len(set(selected)):
        raise ValueError(f"ablation {ablation['id']} selects a case twice")
    return selected


def build_manifest(config: dict[str, Any], cases: list[CaseSpec]) -> list[RowSpec]:
    rows = [
        RowSpec(item.case_id, condition["id"], 1.0)
        for item in cases
        for condition in config["primary_conditions"]
    ]
    for ablation in config["ablations"]:
        identifiers = _ablation_case_ids(ablation, cases)
        if len(identifiers) != int(ablation["expected_rows"]):
            raise ValueError(f"ablation {ablation['id']} row count changed")
        rows.extend(
            RowSpec(case_id, str(ablation["id"]), float(ablation["uncertainty_scale"]))
            for case_id in identifiers
        )
    return rows


def manifest_hash(rows: list[RowSpec]) -> str:
    payload = json.dumps(
        [asdict(item) for item in rows], sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_structure(config: dict[str, Any], hardware: dict[str, Any]) -> tuple[list[CaseSpec], list[RowSpec]]:
    if config.get("protocol") != "wp2_safety_manuscript_protected_v1":
        raise ValueError("unexpected protected protocol")
    if config.get("protected_seed_range") != [60000, 64999]:
        raise ValueError("protected seed range changed")
    if config.get("protected_seeds_accessed") is not False:
        raise ValueError("the frozen configuration must not claim seed access")
    if config.get("execution_requires_external_authorization") is not True:
        raise ValueError("external authorization guard was removed")
    if [item["id"] for item in config["primary_conditions"]] != [
        "P", "N", "D0", "L_DR", "L_CE"
    ]:
        raise ValueError("primary condition order changed")
    if config["condition_aliases"] != [
        {
            "id": "A_PREFIX",
            "identical_to": "D0",
            "reason": "Both remove the coordinated prefix and retain independent stopping; duplicate execution is prohibited.",
        },
        {
            "id": "A_Q16",
            "identical_to": "P",
            "reason": "The primary proposed method uses the 16-expansion quota.",
        },
        {
            "id": "A_U10",
            "identical_to": "P",
            "reason": "The primary proposed method uses the 1.0x uncertainty bounds.",
        },
    ]:
        raise ValueError("condition alias contract changed")
    if [item["id"] for item in config["ablations"]] != [
        "A_RESET", "A_ROUTE", "A_SYNC", "A_Q8", "A_Q32", "A_U05", "A_U15"
    ]:
        raise ValueError("ablation order changed")
    expected_blocks = [
        (2, 60000, 60049, 1000, ("crossing", "terminal_admissible_obstacle"), 35.0),
        (4, 60100, 60149, 1000, ("rrs_intersection", "obstacle"), 50.0),
        (6, 60200, 60249, 1000, ("radial_intersection", "radial_obstacle"), 75.0),
        (8, 60300, 60349, 1000, ("radial_intersection", "radial_obstacle"), 100.0),
    ]
    observed_blocks = [
        (
            int(item["agents"]), int(item["scenario_seed_start"]),
            int(item["scenario_seed_end"]), int(item["noise_seed_offset"]),
            tuple(item["families_by_parity"]), float(item["duration_seconds"]),
        )
        for item in config["randomized_blocks"]
    ]
    if observed_blocks != expected_blocks:
        raise ValueError("randomized protected blocks changed")
    if config["controller"] != {
        "mission_prefix_steps": 25,
        "mission_prefix_seconds": 0.5,
        "handoff_lead_steps": 25,
        "maximum_plan_steps": 300,
        "expansion_quota_per_sample": 16,
        "measurement_suffix_tube_reset_enabled": True,
        "terminal_guidance_slack_m": 0.02,
        "route_center_clearance_m": 0.25,
    }:
        raise ValueError("proposed controller contract changed")
    cases = expand_cases(config)
    rows = build_manifest(config, cases)
    counts = config["expected_counts"]
    observed = {
        "randomized_cases": sum(not item.fixed for item in cases),
        "fixed_cases": sum(item.fixed for item in cases),
        "total_cases": len(cases),
        "primary_rows": len(cases) * len(config["primary_conditions"]),
        "ablation_rows": len(rows) - len(cases) * len(config["primary_conditions"]),
        "executed_rows": len(rows),
        "aliased_rows_not_executed": len(cases) + 20 + 20,
    }
    if observed != counts:
        raise ValueError(f"frozen counts changed: {observed}")
    identifiers = [item.case_id for item in cases]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("case identifiers are not unique")
    scenario_seeds = [item.scenario_seed for item in cases if item.scenario_seed is not None]
    noise_seeds = [item.noise_seed for item in cases]
    if len(scenario_seeds) != len(set(scenario_seeds)) or len(noise_seeds) != len(set(noise_seeds)):
        raise ValueError("seed reuse within a seed role")
    if set(scenario_seeds) & set(noise_seeds):
        raise ValueError("scenario and noise seed domains overlap")
    protected = range(60000, 65000)
    if any(seed not in protected for seed in [*scenario_seeds, *noise_seeds]):
        raise ValueError("case seed lies outside the protected range")
    if hardware["runtime_contract"] != {
        "processes": 1,
        "parallel_case_execution": False,
        "omp_num_threads": 1,
        "openblas_num_threads": 1,
        "mkl_num_threads": 1,
        "sample_period_seconds": 0.02,
        "deadline_ms": 20.0,
        "timing_includes": "safety filter and online incremental planning work reported by the simulator",
        "execution_note": "Run on AC power with nonessential foreground applications closed; record any deviation before the first protected rollout.",
    }:
        raise ValueError("runtime hardware contract changed")
    return cases, rows


def validate_frozen(
    config_path: Path = DEFAULT_CONFIG,
    hardware_path: Path = DEFAULT_HARDWARE,
    *,
    require_frozen_hashes: bool = True,
) -> dict[str, Any]:
    config, config_sha = _load_json(config_path)
    hardware, hardware_sha = _load_json(hardware_path)
    cases, rows = _validate_structure(config, hardware)
    implementation_sha, implementation_files = implementation_hash()
    if require_frozen_hashes:
        if config["implementation_sha256"] != implementation_sha:
            raise ValueError("implementation hash does not match frozen configuration")
        if config["hardware_record_sha256"] != hardware_sha:
            raise ValueError("hardware hash does not match frozen configuration")
        if hardware["workspace_versioning"]["implementation_sha256"] != implementation_sha:
            raise ValueError("hardware record implementation hash mismatch")
    return {
        "status": "dry_run_validated",
        "protocol": config["protocol"],
        "configuration_sha256": config_sha,
        "implementation_sha256": implementation_sha,
        "hardware_record_sha256": hardware_sha,
        "manifest_sha256": manifest_hash(rows),
        "implementation_files": implementation_files,
        "case_count": len(cases),
        "row_count": len(rows),
        "primary_row_count": config["expected_counts"]["primary_rows"],
        "ablation_row_count": config["expected_counts"]["ablation_rows"],
        "protected_seed_range": config["protected_seed_range"],
        "protected_seeds_accessed": False,
        "scenario_generation_performed": False,
        "noise_generation_performed": False,
        "external_authorization_required": True,
        "configuration_status": config["configuration_status"],
        "cases": [asdict(item) for item in cases],
        "manifest": [asdict(item) for item in rows],
    }


def _load_runtime() -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    source = ROOT / "src"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from ma_isrl import (  # noqa: PLC0415
        MultiUAVNoise,
        RobustSampledDataBounds,
        analyze_multi_uav,
        certify_hover_terminal_set,
        default_multi_uav_params,
        four_uav_intersection_scenario,
        four_uav_obstacle_scenario,
        randomized_four_uav_obstacle_case,
        randomized_four_uav_rrs_intersection_case,
        randomized_radial_uav_case,
        randomized_two_uav_crossing_case,
        randomized_two_uav_terminal_admissible_obstacle_case,
        simulate_multi_uav,
        terminal_admissible_four_uav_dense_start_case,
        terminal_admissible_two_uav_obstacle_case,
        two_uav_bottleneck_scenario,
        two_uav_crossing_scenario,
        two_uav_symmetric_scenario,
    )
    return locals()


def _bounds(runtime: dict[str, Any], config: dict[str, Any], scale: float):
    uncertainty = config["uncertainty"]
    return runtime["RobustSampledDataBounds"](
        position_error_inf=scale * uncertainty["position_error_inf_m"],
        velocity_error_inf=scale * uncertainty["velocity_error_inf_mps"],
        process_acceleration_inf=scale * uncertainty["process_acceleration_inf_mps2"],
        sample_period=config["sample_period_seconds"],
    )


def _noise(runtime: dict[str, Any], config: dict[str, Any], scale: float):
    uncertainty = config["uncertainty"]
    return runtime["MultiUAVNoise"](
        scale * uncertainty["position_error_inf_m"],
        scale * uncertainty["velocity_error_inf_mps"],
        scale * uncertainty["process_acceleration_inf_mps2"],
    )


def _build_case(runtime: dict[str, Any], case: CaseSpec, bounds: Any, *, legacy_route: bool):
    clearance = None if legacy_route else 0.25
    if not case.fixed:
        seed = int(case.scenario_seed)
        if case.agents == 2 and case.family == "crossing":
            return runtime["randomized_two_uav_crossing_case"](seed)
        if case.agents == 2 and case.family == "terminal_admissible_obstacle":
            return runtime["randomized_two_uav_terminal_admissible_obstacle_case"](
                seed, bounds=bounds, terminal_construction_slack=0.02,
                route_center_clearance=clearance,
            )
        if case.agents == 4 and case.family == "rrs_intersection":
            return runtime["randomized_four_uav_rrs_intersection_case"](seed)
        if case.agents == 4 and case.family == "obstacle":
            return runtime["randomized_four_uav_obstacle_case"](
                seed, route_center_clearance=clearance
            )
        if case.agents in (6, 8):
            return runtime["randomized_radial_uav_case"](
                seed, case.agents, with_obstacle=case.family == "radial_obstacle"
            )
    if case.family == "two_crossing":
        return runtime["two_uav_crossing_scenario"](), None
    if case.family == "two_terminal_obstacle":
        return runtime["terminal_admissible_two_uav_obstacle_case"](
            bounds=bounds, terminal_construction_slack=0.02
        )
    if case.family == "two_symmetric":
        return runtime["two_uav_symmetric_scenario"](), None
    if case.family == "two_bottleneck":
        return runtime["two_uav_bottleneck_scenario"](), None
    if case.family == "four_intersection":
        return runtime["four_uav_intersection_scenario"](), None
    if case.family == "four_obstacle":
        return runtime["four_uav_obstacle_scenario"](
            route_center_clearance=clearance
        ), None
    if case.family == "four_terminal_dense":
        return runtime["terminal_admissible_four_uav_dense_start_case"](
            bounds=bounds, terminal_construction_slack=0.02
        )
    if case.family in {
        "six_radial_intersection", "six_radial_obstacle",
        "eight_radial_intersection", "eight_radial_obstacle",
    }:
        return runtime["randomized_radial_uav_case"](
            int(case.scenario_seed), case.agents,
            with_obstacle=case.family.endswith("obstacle"),
        )
    raise ValueError(f"unsupported protected case {case}")


def _proposed_kwargs(config: dict[str, Any], *, quota: int = 16, reset: bool = True, incremental: bool = True) -> dict[str, Any]:
    controller = config["controller"]
    kwargs = {
        "successor_feasibility_enabled": True,
        "terminal_hover_backup_enabled": True,
        "coordinated_backup_enabled": True,
        "coordinated_prefix_steps": int(controller["mission_prefix_steps"]),
        "coordinated_terminal_guidance_slack": float(controller["terminal_guidance_slack_m"]),
        "coordinated_incremental_planner_enabled": bool(incremental),
        "coordinated_measurement_tube_reset_enabled": bool(reset),
    }
    if incremental:
        kwargs.update(
            coordinated_handoff_lead_steps=int(controller["handoff_lead_steps"]),
            coordinated_planner_expansion_quota=int(quota),
        )
    return kwargs


def _condition_kwargs(condition: str, config: dict[str, Any]) -> tuple[bool, bool, dict[str, Any]]:
    if condition == "N":
        return False, False, {}
    if condition in {"D0", "A_PREFIX"}:
        return True, False, {
            "successor_feasibility_enabled": True,
            "terminal_hover_backup_enabled": True,
            "finite_horizon_backup_enabled": True,
        }
    if condition == "L_DR":
        return True, False, {"safety_filter_kind": "equal_responsibility"}
    if condition == "L_CE":
        return True, False, {"safety_filter_kind": "circulation_embedded"}
    if condition == "A_RESET":
        return True, False, _proposed_kwargs(config, reset=False)
    if condition == "A_ROUTE":
        return True, True, _proposed_kwargs(config)
    if condition == "A_SYNC":
        return True, False, _proposed_kwargs(config, incremental=False)
    if condition == "A_Q8":
        return True, False, _proposed_kwargs(config, quota=8)
    if condition == "A_Q32":
        return True, False, _proposed_kwargs(config, quota=32)
    if condition in {"A_U05", "A_U15", "P"}:
        return True, False, _proposed_kwargs(config)
    raise ValueError(f"unknown condition {condition}")


def _p_failures(metrics: dict[str, float], rules: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    for key, label in {
        "pairwise_violation_fraction": "pairwise violation",
        "obstacle_violation_fraction": "obstacle violation",
        "safety_fallback_fraction": "fallback",
        "safety_deadline_miss_fraction": "deadline miss",
        "deadlock_detected": "deadlock",
    }.items():
        if metrics[key] != 0.0:
            failures.append(label)
    for key, label in {
        "backup_plan_availability_fraction": "backup availability",
        "all_goals_reached_5cm": "goal completion",
        "all_waypoints_completed": "waypoint completion",
    }.items():
        if metrics[key] != 1.0:
            failures.append(label)
    if metrics["maximum_action_limit_ratio"] > rules["maximum_action_limit_ratio"]:
        failures.append("action limit")
    if metrics["maximum_action_slew_ratio"] > rules["maximum_slew_ratio"]:
        failures.append("slew limit")
    if metrics["safety_p99_solve_ms"] >= rules["maximum_case_p99_control_ms_exclusive"]:
        failures.append("p99 control time")
    if metrics["safety_max_solve_ms"] >= rules["maximum_case_max_control_ms_exclusive"]:
        failures.append("maximum control time")
    if metrics["coordinated_incremental_expansion_max"] > rules["maximum_incremental_expansions_per_sample"]:
        failures.append("work quota")
    if metrics["coordinated_prefix_reuse_fraction"] <= rules["minimum_prefix_reuse_fraction_exclusive"]:
        failures.append("prefix reuse")
    return failures


def _authorization(path: Path, validation: dict[str, Any]) -> dict[str, Any]:
    authorization, _ = _load_json(path)
    expected = {
        "protocol": validation["protocol"],
        "configuration_sha256": validation["configuration_sha256"],
        "implementation_sha256": validation["implementation_sha256"],
        "hardware_record_sha256": validation["hardware_record_sha256"],
        "manifest_sha256": validation["manifest_sha256"],
    }
    if any(authorization.get(key) != value for key, value in expected.items()):
        raise PermissionError("authorization is not bound to the frozen hashes")
    if authorization.get("approved") is not True:
        raise PermissionError("protected execution has not been approved")
    if not str(authorization.get("signed_by", "")).strip() or not str(authorization.get("signed_at", "")).strip():
        raise PermissionError("authorization lacks signer or timestamp")
    declaration = "I approve one-way protected execution without tuning, replacement, deletion, or rerun."
    if authorization.get("declaration") != declaration:
        raise PermissionError("authorization declaration changed")
    return authorization


def _route_contract_clearance(scenario: Any) -> float | None:
    if not scenario.obstacles:
        return None
    values = [
        float(
            __import__("numpy").linalg.norm(waypoint - obstacle.center)
            - obstacle.effective_radius
            - scenario.vehicle_radius
        )
        for route in scenario.waypoints
        for waypoint in route
        for obstacle in scenario.obstacles
    ]
    return min(values) if values else None


def execute_protected(
    config_path: Path,
    hardware_path: Path,
    authorization_path: Path,
    output: Path,
) -> dict[str, Any]:
    validation = validate_frozen(config_path, hardware_path)
    authorization = _authorization(authorization_path, validation)
    config, _ = _load_json(config_path)
    hardware, _ = _load_json(hardware_path)
    runtime = _load_runtime()
    cases = expand_cases(config)
    case_by_id = {item.case_id: item for item in cases}
    rows = build_manifest(config, cases)
    summary_path = output / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        frozen = {
            key: validation[key]
            for key in (
                "configuration_sha256", "implementation_sha256",
                "hardware_record_sha256", "manifest_sha256",
            )
        }
        if any(summary.get(key) != value for key, value in frozen.items()):
            raise RuntimeError("existing protected output uses different frozen hashes")
        if summary.get("status") in {"complete", "stopped"}:
            raise RuntimeError("protected campaign cannot be rerun after completion or stop")
    else:
        summary = {
            "status": "preflight",
            "protocol": config["protocol"],
            "protected_seeds_accessed": True,
            "configuration_sha256": validation["configuration_sha256"],
            "implementation_sha256": validation["implementation_sha256"],
            "hardware_record_sha256": validation["hardware_record_sha256"],
            "manifest_sha256": validation["manifest_sha256"],
            "authorization": authorization,
            "environment": {
                "platform": platform.platform(),
                "python": sys.version,
                "thread_environment": {
                    key: os.environ[key]
                    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
                },
                "frozen_hardware": hardware,
            },
            "case_preflights": [],
            "sensitivity_preflights": [],
            "rows": [],
            "active_preflight": None,
            "active_row": None,
        }
        _atomic_json(summary_path, summary)

    if summary.get("active_preflight") is not None or summary.get("active_row") is not None:
        summary["status"] = "stopped"
        summary["stopped_reason"] = "an interrupted protected operation cannot be rerun"
        _atomic_json(summary_path, summary)
        return summary

    preflight_ids = {item["case_id"] for item in summary["case_preflights"]}
    route_contract_ids = set(
        _ablation_case_ids(
            next(item for item in config["ablations"] if item["id"] == "A_ROUTE"),
            cases,
        )
    )
    for case in cases:
        if case.case_id in preflight_ids:
            continue
        summary["active_preflight"] = {"case_id": case.case_id, "uncertainty_scale": 1.0}
        _atomic_json(summary_path, summary)
        bounds = _bounds(runtime, config, 1.0)
        scenario, params = _build_case(runtime, case, bounds, legacy_route=False)
        effective_params = runtime["default_multi_uav_params"](case.agents) if params is None else tuple(params)
        certificate = runtime["certify_hover_terminal_set"](scenario, effective_params, bounds)
        route_clearance = (
            _route_contract_clearance(scenario)
            if case.case_id in route_contract_ids
            else None
        )
        route_admitted = route_clearance is None or route_clearance >= 0.25 - 1e-10
        record = {
            "case_id": case.case_id,
            "admitted": bool(certificate.admitted and route_admitted),
            "terminal_admitted": certificate.admitted,
            "route_admitted": route_admitted,
            "minimum_vehicle_inflated_waypoint_clearance_m": route_clearance,
            "reasons": list(certificate.reasons) + ([] if route_admitted else ["route clearance below 0.25 m"]),
        }
        summary["case_preflights"].append(record)
        summary["active_preflight"] = None
        _atomic_json(summary_path, summary)
        if not record["admitted"]:
            summary["status"] = "stopped"
            summary["stopped_reason"] = f"primary preflight rejected {case.case_id}"
            _atomic_json(summary_path, summary)
            return summary

    sensitivity_keys = sorted(
        {
            (item.case_id, item.uncertainty_scale)
            for item in rows
            if item.uncertainty_scale != 1.0
        }
    )
    sensitivity_done = {
        (item["case_id"], float(item["uncertainty_scale"]))
        for item in summary["sensitivity_preflights"]
    }
    for case_id, scale in sensitivity_keys:
        if (case_id, scale) in sensitivity_done:
            continue
        summary["active_preflight"] = {"case_id": case_id, "uncertainty_scale": scale}
        _atomic_json(summary_path, summary)
        case = case_by_id[case_id]
        bounds = _bounds(runtime, config, scale)
        scenario, params = _build_case(runtime, case, bounds, legacy_route=False)
        effective_params = runtime["default_multi_uav_params"](case.agents) if params is None else tuple(params)
        certificate = runtime["certify_hover_terminal_set"](scenario, effective_params, bounds)
        summary["sensitivity_preflights"].append(
            {
                "case_id": case_id,
                "uncertainty_scale": scale,
                "admitted": certificate.admitted,
                "reasons": list(certificate.reasons),
            }
        )
        summary["active_preflight"] = None
        _atomic_json(summary_path, summary)

    summary["status"] = "running"
    _atomic_json(summary_path, summary)
    completed = {(item["case_id"], item["condition"]) for item in summary["rows"]}
    sensitivity_admission = {
        (item["case_id"], float(item["uncertainty_scale"])): bool(item["admitted"])
        for item in summary["sensitivity_preflights"]
    }
    for index, row_spec in enumerate(rows, start=1):
        key = (row_spec.case_id, row_spec.condition)
        if key in completed:
            continue
        case = case_by_id[row_spec.case_id]
        scale = row_spec.uncertainty_scale
        bounds = _bounds(runtime, config, scale)
        noise = _noise(runtime, config, scale)
        safety_enabled, legacy_route, kwargs = _condition_kwargs(row_spec.condition, config)
        summary["active_row"] = asdict(row_spec)
        _atomic_json(summary_path, summary)
        started = perf_counter()
        metrics = None
        attempts: list[dict[str, Any]] = []
        exception = None
        if scale != 1.0 and not sensitivity_admission[(case.case_id, scale)]:
            exception = "SensitivityPreflightRejection: terminal set not admitted"
        else:
            scenario, params = _build_case(runtime, case, bounds, legacy_route=legacy_route)
            effective_params = runtime["default_multi_uav_params"](case.agents) if params is None else tuple(params)
            try:
                result = runtime["simulate_multi_uav"](
                    scenario,
                    duration=case.duration_seconds,
                    params=effective_params,
                    noise=noise,
                    noise_seed=case.noise_seed,
                    safety_enabled=safety_enabled,
                    robust_sampled_data_bounds=bounds,
                    **kwargs,
                )
                metrics = runtime["analyze_multi_uav"](result)
                attempts = [asdict(item) for item in result.coordinated_planner_attempts]
            except Exception as error:
                exception = f"{type(error).__name__}: {error}"
        failures = []
        if row_spec.condition == "P":
            failures = ["exception"] if exception else _p_failures(metrics, config["proposed_hard_rules"])
        row = {
            **asdict(row_spec),
            "agents": case.agents,
            "family": case.family,
            "scenario_seed": case.scenario_seed,
            "noise_seed": case.noise_seed,
            "fixed": case.fixed,
            "duration_seconds": case.duration_seconds,
            "metrics": metrics,
            "planner_attempts": attempts,
            "exception": exception,
            "failures": failures,
            "passed": not failures if row_spec.condition == "P" else exception is None,
            "wall_seconds": perf_counter() - started,
        }
        summary["rows"].append(row)
        summary["active_row"] = None
        completed.add(key)
        _atomic_json(summary_path, summary)
        print(f"[{index:04d}/{len(rows):04d}] {row_spec.case_id} {row_spec.condition}", flush=True)
        critical = {
            "exception", "pairwise violation", "obstacle violation", "fallback",
            "deadline miss", "backup availability", "action limit", "slew limit",
            "p99 control time", "maximum control time", "work quota",
        }
        if row_spec.condition == "P" and critical.intersection(failures):
            summary["status"] = "stopped"
            summary["stopped_reason"] = f"critical P failure in {case.case_id}: {failures}"
            _atomic_json(summary_path, summary)
            return summary
    summary["status"] = "complete"
    summary["proposed_passed"] = all(
        item["passed"] for item in summary["rows"] if item["condition"] == "P"
    )
    _atomic_json(summary_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--hardware", type=Path, default=DEFAULT_HARDWARE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--bootstrap-hashes", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.execute:
        if args.authorization is None:
            raise PermissionError("--execute requires --authorization")
        result = execute_protected(args.config, args.hardware, args.authorization, args.output)
    else:
        result = validate_frozen(
            args.config,
            args.hardware,
            require_frozen_hashes=not args.bootstrap_hashes,
        )
        _atomic_json(args.output / "dry_run.json", result)
    print(json.dumps(_strict(result), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
