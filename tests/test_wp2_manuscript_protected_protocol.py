import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "run_wp2_manuscript_protected.py"
SPEC = importlib.util.spec_from_file_location("manuscript_protected", RUNNER)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_dry_run_expands_exact_manifest_without_loading_runtime(monkeypatch) -> None:
    monkeypatch.setattr(
        MODULE,
        "_load_runtime",
        lambda: (_ for _ in ()).throw(AssertionError("runtime must stay unloaded")),
    )
    result = MODULE.validate_frozen(require_frozen_hashes=False)
    assert result["status"] == "dry_run_validated"
    assert result["case_count"] == 211
    assert result["primary_row_count"] == 1055
    assert result["ablation_row_count"] == 159
    assert result["row_count"] == 1214
    assert result["protected_seeds_accessed"] is False
    assert result["scenario_generation_performed"] is False
    assert result["noise_generation_performed"] is False


def test_frozen_hashes_validate_strictly() -> None:
    result = MODULE.validate_frozen(require_frozen_hashes=True)
    assert result["configuration_sha256"] == "3b7cdc2475e5f404a9eab4707b6980f7f9ba53a4c9d0b748fc56cfb9346677d2"
    assert result["implementation_sha256"] == "513bfc9f51361815f70fbb656611e0e7425258a181529c595d44e31e89a005b3"
    assert result["manifest_sha256"] == "b9005050576c55aa84f34422502f1b5620f0e0a2e530016662d97a32c933a559"


def test_case_seed_domains_are_unique_disjoint_and_protected() -> None:
    config, _ = MODULE._load_json(MODULE.DEFAULT_CONFIG)
    cases = MODULE.expand_cases(config)
    scenario = [item.scenario_seed for item in cases if item.scenario_seed is not None]
    noise = [item.noise_seed for item in cases]
    assert len(scenario) == len(set(scenario))
    assert len(noise) == len(set(noise))
    assert set(scenario).isdisjoint(noise)
    assert all(60000 <= item <= 64999 for item in [*scenario, *noise])
    assert {item.agents for item in cases} == {2, 4, 6, 8}


def test_primary_family_balance_and_fixed_stresses_are_exact() -> None:
    config, _ = MODULE._load_json(MODULE.DEFAULT_CONFIG)
    cases = MODULE.expand_cases(config)
    randomized = [item for item in cases if not item.fixed]
    for agents in (2, 4, 6, 8):
        block = [item for item in randomized if item.agents == agents]
        assert len(block) == 50
        counts = {}
        for item in block:
            counts[item.family] = counts.get(item.family, 0) + 1
        assert sorted(counts.values()) == [25, 25]
    assert len([item for item in cases if item.fixed]) == 11


def test_ablation_scopes_and_aliases_are_frozen() -> None:
    config, _ = MODULE._load_json(MODULE.DEFAULT_CONFIG)
    cases = MODULE.expand_cases(config)
    observed = {
        item["id"]: len(MODULE._ablation_case_ids(item, cases))
        for item in config["ablations"]
    }
    assert observed == {
        "A_RESET": 16,
        "A_ROUTE": 51,
        "A_SYNC": 12,
        "A_Q8": 20,
        "A_Q32": 20,
        "A_U05": 20,
        "A_U15": 20,
    }
    assert [(item["id"], item["identical_to"]) for item in config["condition_aliases"]] == [
        ("A_PREFIX", "D0"),
        ("A_Q16", "P"),
        ("A_U10", "P"),
    ]


def test_execute_requires_hash_bound_positive_authorization(tmp_path: Path) -> None:
    validation = MODULE.validate_frozen(require_frozen_hashes=False)
    authorization = {
        "protocol": validation["protocol"],
        "configuration_sha256": validation["configuration_sha256"],
        "implementation_sha256": validation["implementation_sha256"],
        "hardware_record_sha256": validation["hardware_record_sha256"],
        "manifest_sha256": validation["manifest_sha256"],
        "approved": False,
        "signed_by": "",
        "signed_at": "",
        "declaration": "I approve one-way protected execution without tuning, replacement, deletion, or rerun.",
    }
    path = tmp_path / "authorization.json"
    path.write_text(json.dumps(authorization), encoding="utf-8")
    with pytest.raises(PermissionError, match="has not been approved"):
        MODULE._authorization(path, validation)


def test_p_hard_rules_use_strict_runtime_and_quota_boundaries() -> None:
    config, _ = MODULE._load_json(MODULE.DEFAULT_CONFIG)
    metrics = {
        "pairwise_violation_fraction": 0.0,
        "obstacle_violation_fraction": 0.0,
        "safety_fallback_fraction": 0.0,
        "safety_deadline_miss_fraction": 0.0,
        "deadlock_detected": 0.0,
        "backup_plan_availability_fraction": 1.0,
        "all_goals_reached_5cm": 1.0,
        "all_waypoints_completed": 1.0,
        "maximum_action_limit_ratio": 1.0,
        "maximum_action_slew_ratio": 1.0,
        "safety_p99_solve_ms": 19.999,
        "safety_max_solve_ms": 19.999,
        "coordinated_incremental_expansion_max": 16.0,
        "coordinated_prefix_reuse_fraction": 0.001,
    }
    assert MODULE._p_failures(metrics, config["proposed_hard_rules"]) == []
    metrics["safety_max_solve_ms"] = 20.0
    metrics["coordinated_incremental_expansion_max"] = 17.0
    failures = MODULE._p_failures(metrics, config["proposed_hard_rules"])
    assert "maximum control time" in failures
    assert "work quota" in failures
