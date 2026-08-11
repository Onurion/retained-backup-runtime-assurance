"""Validate or execute protected WP2 V2 with robust checkpoint I/O.

V2 inherits the frozen V1 scientific design, shifts every case and noise seed
to a disjoint untouched allocation, and changes only checkpoint infrastructure.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any

import run_wp2_manuscript_protected as base
from wp2_protected_checkpoint import atomic_json, strict_json


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_v2.json"
DEFAULT_HARDWARE = ROOT / "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_hardware_v2.json"
DEFAULT_OUTPUT = ROOT / "results/ma_isrl/wp2/manuscript_protected_v2"
BASE_CONFIG = ROOT / "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_v1.json"
IMPLEMENTATION_FILES = (
    "run_wp2_manuscript_protected_v2.py",
    "run_wp2_manuscript_protected.py",
    "wp2_protected_checkpoint.py",
    *tuple(
        str(path.relative_to(ROOT)).replace("\\", "/")
        for path in sorted((ROOT / "src/ma_isrl").glob("*.py"))
    ),
)

_BASE_LOAD_JSON = base._load_json
_BASE_VALIDATE_STRUCTURE = base._validate_structure


def _shift_case_id(identifier: str, shift: int) -> str:
    match = re.search(r"_(\d+)$", identifier)
    if match is None:
        raise ValueError(f"case identifier lacks a numeric seed suffix: {identifier}")
    return identifier[: match.start(1)] + str(int(match.group(1)) + shift)


def _shift_seed_fields(config: dict[str, Any], shift: int) -> dict[str, Any]:
    shifted = deepcopy(config)
    for block in shifted["randomized_blocks"]:
        block["scenario_seed_start"] += shift
        block["scenario_seed_end"] += shift
    for case in shifted["fixed_cases"]:
        case["id"] = _shift_case_id(case["id"], shift)
        if case["scenario_seed"] is not None:
            case["scenario_seed"] += shift
        case["noise_seed"] += shift
    for ablation in shifted["ablations"]:
        for selector in ablation.get("randomized_selectors", []):
            selector["scenario_seed_start"] += shift
            selector["scenario_seed_end"] += shift
        if "case_ids" in ablation:
            ablation["case_ids"] = [
                _shift_case_id(item, shift) for item in ablation["case_ids"]
            ]
        if "fixed_case_ids" in ablation:
            ablation["fixed_case_ids"] = [
                _shift_case_id(item, shift)
                for item in ablation["fixed_case_ids"]
            ]
    return shifted


def _materialize_config(path: Path) -> tuple[dict[str, Any], str]:
    overlay_raw = path.read_bytes()
    overlay = json.loads(overlay_raw.decode("utf-8"))
    base_raw = BASE_CONFIG.read_bytes()
    base_sha = hashlib.sha256(base_raw).hexdigest()
    if overlay.get("base_configuration_sha256") != base_sha:
        raise ValueError("V2 base-configuration hash mismatch")
    source = json.loads(base_raw.decode("utf-8"))
    shift = int(overlay["seed_shift"])
    config = _shift_seed_fields(source, shift)
    config.update(
        protocol=overlay["protocol"],
        frozen_date=overlay["frozen_date"],
        configuration_status=overlay["configuration_status"],
        implementation_sha256=overlay["implementation_sha256"],
        hardware_record_sha256=overlay["hardware_record_sha256"],
        v2_manifest_sha256=overlay["manifest_sha256"],
        v2_seed_shift=shift,
        v2_retired_seed_roles=overlay["retired_seed_roles"],
        v2_checkpoint_contract=overlay["checkpoint_contract"],
    )
    composite = hashlib.sha256(base_raw + b"\0" + overlay_raw).hexdigest()
    return config, composite


def _load_json(path: Path) -> tuple[dict[str, Any], str]:
    if path.resolve() == DEFAULT_CONFIG.resolve():
        return _materialize_config(path)
    return _BASE_LOAD_JSON(path)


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


def _validate_structure(
    config: dict[str, Any], hardware: dict[str, Any]
) -> tuple[list[base.CaseSpec], list[base.RowSpec]]:
    if config.get("protocol") != "wp2_safety_manuscript_protected_v2":
        raise ValueError("unexpected protected V2 protocol")
    if config.get("v2_seed_shift") != 2000:
        raise ValueError("V2 seed shift changed")
    legacy = _shift_seed_fields(config, -2000)
    legacy["protocol"] = "wp2_safety_manuscript_protected_v1"
    _BASE_VALIDATE_STRUCTURE(legacy, hardware)

    cases = base.expand_cases(config)
    rows = base.build_manifest(config, cases)
    observed_blocks = [
        (
            item["scenario_seed_start"],
            item["scenario_seed_end"],
            item["noise_seed_offset"],
        )
        for item in config["randomized_blocks"]
    ]
    if observed_blocks != [
        (62000, 62049, 1000),
        (62100, 62149, 1000),
        (62200, 62249, 1000),
        (62300, 62349, 1000),
    ]:
        raise ValueError("V2 randomized allocation changed")
    scenario = {item.scenario_seed for item in cases if item.scenario_seed is not None}
    noise = {item.noise_seed for item in cases}
    retired = config["v2_retired_seed_roles"]
    retired_scenario = set(range(*retired["scenario_seed_half_open_range"]))
    retired_noise = set(range(*retired["noise_seed_half_open_range"]))
    if scenario & retired_scenario or noise & retired_noise:
        raise ValueError("V2 allocation overlaps an exposed V1 seed role")
    if scenario & noise:
        raise ValueError("V2 scenario and noise seed roles overlap")
    if any(item < 60000 or item > 64999 for item in scenario | noise):
        raise ValueError("V2 seed lies outside the protected range")
    if config["v2_checkpoint_contract"] != {
        "writer": "fsync_then_replace_with_cooperative_lock_and_bounded_retry",
        "monitor": "read_wp2_protected_status.py_only",
        "replace_attempts": 80,
        "persistent_failure": "terminate_and_preserve_temporary_checkpoint",
    }:
        raise ValueError("V2 checkpoint contract changed")
    if base.manifest_hash(rows) != config["v2_manifest_sha256"]:
        raise ValueError("V2 manifest hash changed")
    return cases, rows


base._load_json = _load_json
base._validate_structure = _validate_structure
base.implementation_hash = implementation_hash
base._atomic_json = atomic_json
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
        raise ValueError("V2 runner accepts only the frozen V2 overlay")
    if args.execute:
        if args.authorization is None:
            raise PermissionError("--execute requires --authorization")
        result = base.execute_protected(
            args.config, args.hardware, args.authorization, args.output
        )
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
                }
            ),
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
