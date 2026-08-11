"""Protected WP2 V3: unchanged controller, empirical wall-clock reporting."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from typing import Any

from wp2_protected_checkpoint import atomic_json, strict_json


ROOT = Path(__file__).resolve().parent
_BASE_MODULE_NAME = "_wp2_manuscript_protected_v1_for_v3"
_BASE_SPEC = importlib.util.spec_from_file_location(
    _BASE_MODULE_NAME, ROOT / "run_wp2_manuscript_protected.py"
)
if _BASE_SPEC is None or _BASE_SPEC.loader is None:
    raise ImportError("cannot load the isolated V1 protected runner")
base = importlib.util.module_from_spec(_BASE_SPEC)
sys.modules[_BASE_MODULE_NAME] = base
_BASE_SPEC.loader.exec_module(base)

DEFAULT_CONFIG = ROOT / "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_v3.json"
DEFAULT_HARDWARE = ROOT / "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_hardware_v3.json"
DEFAULT_OUTPUT = ROOT / "results/ma_isrl/wp2/manuscript_protected_v3"
BASE_CONFIG = ROOT / "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_v1.json"
IMPLEMENTATION_FILES = (
    "run_wp2_manuscript_protected_v3.py",
    "run_wp2_manuscript_protected_v2.py",
    "run_wp2_manuscript_protected.py",
    "wp2_protected_checkpoint.py",
    *tuple(
        str(path.relative_to(ROOT)).replace("\\", "/")
        for path in sorted((ROOT / "src/ma_isrl").glob("*.py"))
    ),
)

_BASE_LOAD_JSON = base._load_json
_BASE_LOAD_RUNTIME = base._load_runtime
_V1_VALIDATE_STRUCTURE = base._validate_structure


def _suffix_shift(identifier: str, shift: int) -> str:
    match = re.search(r"_(\d+)$", identifier)
    if match is None:
        raise ValueError(f"case identifier lacks a numeric suffix: {identifier}")
    return identifier[: match.start(1)] + str(int(match.group(1)) + shift)


def _shift_v3_seed_roles(config: dict[str, Any], *, reverse: bool = False) -> dict[str, Any]:
    shifted = deepcopy(config)
    scenario_shift = -4000 if reverse else 4000
    fixed_noise_shift = 500 if reverse else -500
    target_noise_offset = 1000 if reverse else -3500
    for block in shifted["randomized_blocks"]:
        block["scenario_seed_start"] += scenario_shift
        block["scenario_seed_end"] += scenario_shift
        block["noise_seed_offset"] = target_noise_offset
    for case in shifted["fixed_cases"]:
        case["id"] = _suffix_shift(case["id"], fixed_noise_shift)
        if case["scenario_seed"] is not None:
            case["scenario_seed"] += scenario_shift
        case["noise_seed"] += fixed_noise_shift
    for ablation in shifted["ablations"]:
        for selector in ablation.get("randomized_selectors", []):
            selector["scenario_seed_start"] += scenario_shift
            selector["scenario_seed_end"] += scenario_shift
        if "case_ids" in ablation:
            ablation["case_ids"] = [
                _suffix_shift(
                    item,
                    scenario_shift if item.startswith("r_") else fixed_noise_shift,
                )
                for item in ablation["case_ids"]
            ]
        if "fixed_case_ids" in ablation:
            ablation["fixed_case_ids"] = [
                _suffix_shift(item, fixed_noise_shift)
                for item in ablation["fixed_case_ids"]
            ]
    return shifted


def _materialize_config(path: Path) -> tuple[dict[str, Any], str]:
    overlay_raw = path.read_bytes()
    overlay = json.loads(overlay_raw.decode("utf-8"))
    base_raw = BASE_CONFIG.read_bytes()
    if hashlib.sha256(base_raw).hexdigest() != overlay["base_configuration_sha256"]:
        raise ValueError("V3 base-configuration hash mismatch")
    source = json.loads(base_raw.decode("utf-8"))
    config = _shift_v3_seed_roles(source)
    config.update(
        protocol=overlay["protocol"],
        frozen_date=overlay["frozen_date"],
        configuration_status=overlay["configuration_status"],
        implementation_sha256=overlay["implementation_sha256"],
        hardware_record_sha256=overlay["hardware_record_sha256"],
        v3_manifest_sha256=overlay["manifest_sha256"],
        v3_retired_seed_roles=overlay["retired_seed_roles"],
        v3_checkpoint_contract=overlay["checkpoint_contract"],
        v3_timing_claim=overlay["timing_claim"],
    )
    for key in (
        "deadline_miss_count",
        "maximum_case_p99_control_ms_exclusive",
        "maximum_case_max_control_ms_exclusive",
    ):
        config["proposed_hard_rules"].pop(key)
    config["stop_rules"].pop(
        "stop_immediately_after_p_safety_fallback_backup_timing_or_quota_failure"
    )
    config["stop_rules"][
        "stop_immediately_after_p_safety_fallback_backup_actuator_or_quota_failure"
    ] = True
    config["stop_rules"]["continue_and_report_after_p_timing_event"] = True
    config["statistics"]["timing_quantiles"] = [0.5, 0.95, 0.99, 0.999]
    config["statistics"]["timing_maximum_and_deadline_fraction_reported"] = True
    composite = hashlib.sha256(base_raw + b"\0" + overlay_raw).hexdigest()
    return config, composite


def _load_runtime() -> dict[str, Any]:
    """Add V3 timing statistics without changing the frozen controller source."""

    runtime = _BASE_LOAD_RUNTIME()
    analyze = runtime["analyze_multi_uav"]

    def analyze_with_empirical_timing(result: Any) -> dict[str, float]:
        np = __import__("numpy")
        metrics = analyze(result)
        solve_ms = result.safety_solve_ms
        metrics.update(
            safety_control_sample_count=float(solve_ms.size),
            safety_deadline_miss_count=float(np.sum(result.safety_deadline_miss)),
            safety_p50_solve_ms=float(np.quantile(solve_ms, 0.5)),
            safety_p95_solve_ms=float(np.quantile(solve_ms, 0.95)),
            safety_p999_solve_ms=float(np.quantile(solve_ms, 0.999)),
        )
        return metrics

    runtime["analyze_multi_uav"] = analyze_with_empirical_timing
    return runtime


def _load_json(path: Path) -> tuple[dict[str, Any], str]:
    if path.resolve() == DEFAULT_CONFIG.resolve():
        return _materialize_config(path)
    return _BASE_LOAD_JSON(path)


def implementation_hash() -> tuple[str, list[dict[str, str]]]:
    digest = hashlib.sha256()
    entries: list[dict[str, str]] = []
    for relative in IMPLEMENTATION_FILES:
        raw = (ROOT / relative).read_bytes()
        item_hash = hashlib.sha256(raw).hexdigest()
        entries.append({"path": relative, "sha256": item_hash})
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(raw)
        digest.update(b"\0")
    return digest.hexdigest(), entries


def _validate_structure(
    config: dict[str, Any], hardware: dict[str, Any]
) -> tuple[list[base.CaseSpec], list[base.RowSpec]]:
    if config.get("protocol") != "wp2_safety_manuscript_protected_v3":
        raise ValueError("unexpected protected V3 protocol")
    legacy = _shift_v3_seed_roles(config, reverse=True)
    base_config = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    expected_hard_rules = deepcopy(base_config["proposed_hard_rules"])
    for key in (
        "deadline_miss_count",
        "maximum_case_p99_control_ms_exclusive",
        "maximum_case_max_control_ms_exclusive",
    ):
        expected_hard_rules.pop(key)
    if config["proposed_hard_rules"] != expected_hard_rules:
        raise ValueError("V3 non-timing hard rules changed")
    expected_stop_rules = deepcopy(base_config["stop_rules"])
    expected_stop_rules.pop(
        "stop_immediately_after_p_safety_fallback_backup_timing_or_quota_failure"
    )
    expected_stop_rules.update(
        stop_immediately_after_p_safety_fallback_backup_actuator_or_quota_failure=True,
        continue_and_report_after_p_timing_event=True,
    )
    if config["stop_rules"] != expected_stop_rules:
        raise ValueError("V3 stop rules changed")
    expected_statistics = deepcopy(base_config["statistics"])
    expected_statistics.update(
        timing_quantiles=[0.5, 0.95, 0.99, 0.999],
        timing_maximum_and_deadline_fraction_reported=True,
    )
    if config["statistics"] != expected_statistics:
        raise ValueError("V3 statistics changed")
    for key in (
        "protocol", "frozen_date", "configuration_status",
        "implementation_sha256", "hardware_record_sha256",
        "proposed_hard_rules", "stop_rules", "statistics",
    ):
        legacy[key] = deepcopy(base_config[key])
    for key in tuple(legacy):
        if key.startswith("v3_"):
            legacy.pop(key)
    _V1_VALIDATE_STRUCTURE(legacy, hardware)

    cases = base.expand_cases(config)
    rows = base.build_manifest(config, cases)
    scenario = {item.scenario_seed for item in cases if item.scenario_seed is not None}
    noise = {item.noise_seed for item in cases}
    if (min(scenario), max(scenario), min(noise), max(noise)) != (
        64000, 64403, 60500, 60910
    ):
        raise ValueError("V3 seed-role allocation changed")
    if scenario & noise:
        raise ValueError("V3 seed roles overlap")
    retired = config["v3_retired_seed_roles"]
    for role in retired.values():
        exposed = set(range(*role))
        if scenario & exposed or noise & exposed:
            raise ValueError("V3 allocation overlaps an exposed seed role")
    if config["v3_timing_claim"] != {
        "hard_online_expansion_quota": 16,
        "wall_clock_status": "empirical_not_guaranteed",
        "deadline_ms": 20.0,
        "deadline_events": "retain_report_continue",
        "startup_timing": "report_separately",
    }:
        raise ValueError("V3 timing claim changed")
    if base.manifest_hash(rows) != config["v3_manifest_sha256"]:
        raise ValueError("V3 manifest hash changed")
    return cases, rows


def _p_failures(metrics: dict[str, float], rules: dict[str, Any]) -> list[str]:
    """V3 core failures exclude empirical wall-clock timing observations."""

    failures: list[str] = []
    for key, label in {
        "pairwise_violation_fraction": "pairwise violation",
        "obstacle_violation_fraction": "obstacle violation",
        "safety_fallback_fraction": "fallback",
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
    if metrics["coordinated_incremental_expansion_max"] > rules[
        "maximum_incremental_expansions_per_sample"
    ]:
        failures.append("work quota")
    if metrics["coordinated_prefix_reuse_fraction"] <= rules[
        "minimum_prefix_reuse_fraction_exclusive"
    ]:
        failures.append("prefix reuse")
    return failures


def _timing_report(summary: dict[str, Any]) -> dict[str, Any]:
    proposed = [
        item for item in summary.get("rows", [])
        if item.get("condition") == "P" and item.get("metrics") is not None
    ]
    total_samples = sum(
        int(item["metrics"]["safety_control_sample_count"]) for item in proposed
    )
    deadline_misses = sum(
        int(item["metrics"]["safety_deadline_miss_count"]) for item in proposed
    )
    return {
        "p_rows": len(proposed),
        "control_sample_count": total_samples,
        "deadline_miss_count": deadline_misses,
        "deadline_miss_fraction": (
            deadline_misses / total_samples if total_samples else None
        ),
        "deadline_case_count": sum(
            item["metrics"]["safety_deadline_miss_fraction"] > 0.0
            for item in proposed
        ),
        "worst_case_deadline_miss_fraction": max(
            (item["metrics"]["safety_deadline_miss_fraction"] for item in proposed),
            default=None,
        ),
        "worst_case_p99_ms": max(
            (item["metrics"]["safety_p99_solve_ms"] for item in proposed),
            default=None,
        ),
        "worst_case_p999_ms": max(
            (item["metrics"]["safety_p999_solve_ms"] for item in proposed),
            default=None,
        ),
        "worst_single_sample_ms": max(
            (item["metrics"]["safety_max_solve_ms"] for item in proposed),
            default=None,
        ),
        "status": "empirical_not_a_hard_pass_rule",
    }


base._load_json = _load_json
base._load_runtime = _load_runtime
base._validate_structure = _validate_structure
base.implementation_hash = implementation_hash
base._atomic_json = atomic_json
base._p_failures = _p_failures
base.DEFAULT_CONFIG = DEFAULT_CONFIG
base.DEFAULT_HARDWARE = DEFAULT_HARDWARE
base.DEFAULT_OUTPUT = DEFAULT_OUTPUT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--hardware", type=Path, default=DEFAULT_HARDWARE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--authorization", type=Path)
    args = parser.parse_args()
    if args.config.resolve() != DEFAULT_CONFIG.resolve():
        raise ValueError("V3 runner accepts only the frozen V3 overlay")
    if args.execute:
        if args.authorization is None:
            raise PermissionError("--execute requires --authorization")
        result = base.execute_protected(
            args.config, args.hardware, args.authorization, args.output
        )
        result["v3_timing_report"] = _timing_report(result)
        atomic_json(args.output / "summary.json", result)
    else:
        result = base.validate_frozen(args.config, args.hardware)
        atomic_json(args.output / "dry_run.json", result)
    print(
        json.dumps(
            strict_json(
                {
                    "status": result["status"],
                    "protocol": result["protocol"],
                    "case_count": result.get("case_count"),
                    "row_count": result.get("row_count", len(result.get("rows", []))),
                    "configuration_sha256": result.get("configuration_sha256"),
                    "implementation_sha256": result.get("implementation_sha256"),
                    "hardware_record_sha256": result.get("hardware_record_sha256"),
                    "manifest_sha256": result.get("manifest_sha256"),
                    "protected_seeds_accessed": result.get("protected_seeds_accessed"),
                    "timing_report": result.get("v3_timing_report"),
                }
            ),
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
