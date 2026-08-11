import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "run_wp2_manuscript_protected_v2.py"
SPEC = importlib.util.spec_from_file_location("manuscript_protected_v2", RUNNER)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_v2_dry_run_is_hash_frozen_without_loading_runtime(monkeypatch) -> None:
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
    assert result["configuration_sha256"] == "2a39d87fb7c3ca39d7e8617a8d0de03348b00eba64e3c6e33835a4b8054efdf6"
    assert result["implementation_sha256"] == "587ff6a5db65a8731d195fd1b1aca215d9520933cee7d558c4101ad3bdeef55b"
    assert result["hardware_record_sha256"] == "ff50fbc7b1f4e6af4549c90470bb5e0f1322897f45951c02d6c0ce82ac67f912"
    assert result["manifest_sha256"] == "bb7f8a51cf5f1f578e8c296a7120ff5dc34a3039be58837ac3cf45e6103e6272"


def test_v2_seed_roles_are_untouched_disjoint_and_protected() -> None:
    config, _ = MODULE._materialize_config(MODULE.DEFAULT_CONFIG)
    cases = MODULE.base.expand_cases(config)
    scenario = {item.scenario_seed for item in cases if item.scenario_seed is not None}
    noise = {item.noise_seed for item in cases}
    assert len(scenario) == 204
    assert len(noise) == 211
    assert scenario.isdisjoint(noise)
    assert min(scenario) == 62000 and max(scenario) == 62403
    assert min(noise) == 63000 and max(noise) == 63410
    assert scenario.isdisjoint(range(60000, 60404))
    assert noise.isdisjoint(range(61000, 61037))
    assert all(60000 <= item <= 64999 for item in scenario | noise)


def test_v2_scientific_manifest_is_exact_v1_seed_shift() -> None:
    config, _ = MODULE._materialize_config(MODULE.DEFAULT_CONFIG)
    shifted_back = MODULE._shift_seed_fields(config, -2000)
    shifted_back["protocol"] = "wp2_safety_manuscript_protected_v1"
    base_config = json.loads(MODULE.BASE_CONFIG.read_text(encoding="utf-8"))
    for key in (
        "frozen_date",
        "configuration_status",
        "implementation_sha256",
        "hardware_record_sha256",
    ):
        shifted_back[key] = base_config[key]
    for key in tuple(shifted_back):
        if key.startswith("v2_"):
            shifted_back.pop(key)
    assert shifted_back == base_config


def test_v2_unapproved_template_is_rejected_before_runtime(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        MODULE.base,
        "_load_runtime",
        lambda: (_ for _ in ()).throw(AssertionError("runtime must stay unloaded")),
    )
    template = ROOT / "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_authorization_v2.template.json"
    with pytest.raises(PermissionError, match="has not been approved"):
        MODULE.base.execute_protected(
            MODULE.DEFAULT_CONFIG,
            MODULE.DEFAULT_HARDWARE,
            template,
            tmp_path / "protected",
        )
