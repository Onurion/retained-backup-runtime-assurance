import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "run_wp2_manuscript_protected_v3.py"
SPEC = importlib.util.spec_from_file_location("manuscript_protected_v3", RUNNER)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_v3_dry_run_is_hash_frozen_without_loading_runtime(monkeypatch) -> None:
    monkeypatch.setattr(
        MODULE.base,
        "_load_runtime",
        lambda: (_ for _ in ()).throw(AssertionError("runtime must stay unloaded")),
    )
    result = MODULE.base.validate_frozen(MODULE.DEFAULT_CONFIG, MODULE.DEFAULT_HARDWARE)
    assert result["status"] == "dry_run_validated"
    assert result["case_count"] == 211
    assert result["row_count"] == 1214
    assert result["protected_seeds_accessed"] is False
    assert result["scenario_generation_performed"] is False
    assert result["noise_generation_performed"] is False
    assert result["configuration_sha256"] == "89c524f20e88aaf424c14f2d2f26b766cc65e7d14ff0a633d9a8aed739d8e32d"
    assert result["implementation_sha256"] == "e9614b83b7c36a1a9623466c6d84e38e8f369c3cf01884ccf7dd731910df97cb"
    assert result["hardware_record_sha256"] == "50e2c13b35a9ab3439e98c415bacd87b9f0a2021327f2862cbb13bc41019f7fc"
    assert result["manifest_sha256"] == "8b6681d4ae025b33b17c6b7ae9e12a3d49607670d9af362f7b960a7e037117cb"


def test_v3_seed_roles_are_disjoint_from_every_exposed_v1_v2_role() -> None:
    config, _ = MODULE._materialize_config(MODULE.DEFAULT_CONFIG)
    cases = MODULE.base.expand_cases(config)
    scenario = {item.scenario_seed for item in cases if item.scenario_seed is not None}
    noise = {item.noise_seed for item in cases}
    assert len(scenario) == 204
    assert len(noise) == 211
    assert scenario.isdisjoint(noise)
    assert min(scenario) == 64000 and max(scenario) == 64403
    assert min(noise) == 60500 and max(noise) == 60910
    exposed = (
        set(range(60000, 60404))
        | set(range(61000, 61037))
        | set(range(62000, 62404))
        | set(range(63000, 63136))
    )
    assert scenario.isdisjoint(exposed)
    assert noise.isdisjoint(exposed)
    assert all(60000 <= item <= 64999 for item in scenario | noise)


def test_v3_science_is_v1_except_declared_seed_and_timing_changes() -> None:
    config, _ = MODULE._materialize_config(MODULE.DEFAULT_CONFIG)
    restored = MODULE._shift_v3_seed_roles(config, reverse=True)
    base_config = json.loads(MODULE.BASE_CONFIG.read_text(encoding="utf-8"))
    for key in (
        "protocol",
        "frozen_date",
        "configuration_status",
        "implementation_sha256",
        "hardware_record_sha256",
        "proposed_hard_rules",
        "stop_rules",
        "statistics",
    ):
        restored[key] = base_config[key]
    for key in tuple(restored):
        if key.startswith("v3_"):
            restored.pop(key)
    assert restored == base_config

    assert "deadline_miss_count" not in config["proposed_hard_rules"]
    assert "maximum_case_p99_control_ms_exclusive" not in config["proposed_hard_rules"]
    assert "maximum_case_max_control_ms_exclusive" not in config["proposed_hard_rules"]
    assert config["statistics"]["timing_quantiles"] == [0.5, 0.95, 0.99, 0.999]
    assert config["stop_rules"]["continue_and_report_after_p_timing_event"] is True


def _passing_metrics() -> dict[str, float]:
    return {
        "pairwise_violation_fraction": 0.0,
        "obstacle_violation_fraction": 0.0,
        "safety_fallback_fraction": 0.0,
        "safety_deadline_miss_fraction": 0.2,
        "deadlock_detected": 0.0,
        "backup_plan_availability_fraction": 1.0,
        "all_goals_reached_5cm": 1.0,
        "all_waypoints_completed": 1.0,
        "maximum_action_limit_ratio": 1.0,
        "maximum_action_slew_ratio": 1.0,
        "safety_p99_solve_ms": 25.0,
        "safety_max_solve_ms": 40.0,
        "coordinated_incremental_expansion_max": 16.0,
        "coordinated_prefix_reuse_fraction": 0.001,
    }


def test_v3_timing_events_are_reported_but_not_p_failures() -> None:
    config, _ = MODULE._materialize_config(MODULE.DEFAULT_CONFIG)
    metrics = _passing_metrics()
    assert MODULE._p_failures(metrics, config["proposed_hard_rules"]) == []

    metrics["pairwise_violation_fraction"] = 0.001
    metrics["coordinated_incremental_expansion_max"] = 17.0
    failures = MODULE._p_failures(metrics, config["proposed_hard_rules"])
    assert "pairwise violation" in failures
    assert "work quota" in failures


def test_v3_unapproved_template_is_rejected_before_runtime(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        MODULE.base,
        "_load_runtime",
        lambda: (_ for _ in ()).throw(AssertionError("runtime must stay unloaded")),
    )
    template = ROOT / "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_authorization_v3.template.json"
    with pytest.raises(PermissionError, match="has not been approved"):
        MODULE.base.execute_protected(
            MODULE.DEFAULT_CONFIG,
            MODULE.DEFAULT_HARDWARE,
            template,
            tmp_path / "protected",
        )
