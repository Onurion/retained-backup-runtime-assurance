"""The frozen protected campaign must never be silently overwritten."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ma_revision.provenance import (
    EXPERIMENT_TIERS,
    PROTECTED_REGISTRY,
    PROTECTED_SEED_RANGE,
    ProtectedArtifactError,
    ProvenanceMixingError,
    SEED_DOMAINS,
    SeedDomainError,
    assert_no_tier_mixing,
    assert_seed_in_tier,
    assert_writable,
    campaign_directory,
    dataset_tier,
    is_protected,
    provenance_stamp,
    sha256_json,
    verify_protected_registry,
    write_json_guarded,
)


PROTECTED_TARGETS = (
    "results/ma_isrl/wp2/manuscript_protected_v3/summary.json",
    "results/ma_isrl/wp2/manuscript_protected_v3/manuscript_package/manuscript_tables.md",
    "results/ma_isrl/wp2/manuscript_protected_v1/summary.json",
    "results/ma_isrl/wp2/manuscript_protected_v2/summary.json",
    "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_v1.json",
    "configs/ma_isrl/wp2_coordinated_backup/manuscript_protected_hardware_v3.json",
    "experiments/protected/REGISTRY.json",
)


@pytest.mark.parametrize("relative", PROTECTED_TARGETS)
def test_protected_paths_are_recognised(relative: str) -> None:
    assert is_protected(relative)


@pytest.mark.parametrize("relative", PROTECTED_TARGETS)
def test_writing_a_protected_artifact_fails_loudly(relative: str) -> None:
    with pytest.raises(ProtectedArtifactError):
        assert_writable(relative)
    with pytest.raises(ProtectedArtifactError):
        write_json_guarded(relative, {"tampered": True})


def test_new_experiment_paths_are_writable() -> None:
    assert not is_protected("experiments/development/example/summary.json")
    assert not is_protected("results/ma_isrl/wp2/coordinated_backup_large_development_v6")
    assert assert_writable("experiments/ablations/example/summary.json")


def test_protected_tier_directory_cannot_be_created_by_a_runner() -> None:
    with pytest.raises(ProtectedArtifactError):
        campaign_directory("protected", "another_campaign")


def test_campaign_directory_rejects_unknown_tier_and_path_segments() -> None:
    with pytest.raises(ValueError):
        campaign_directory("nonexistent_tier", "x", create=False)
    with pytest.raises(ValueError):
        campaign_directory("development", "a/b", create=False)


def test_experiment_tiers_have_directories() -> None:
    for tier in EXPERIMENT_TIERS:
        assert (Path("experiments") / tier).is_dir()


# --------------------------------------------------------------------------
# Seed domains
# --------------------------------------------------------------------------


def test_seed_domains_are_pairwise_disjoint() -> None:
    spans: list[tuple[int, int, str]] = []
    for name, domain in SEED_DOMAINS.items():
        spans.append((domain.scenario_start, domain.scenario_end, f"{name}.scenario"))
        spans.append((domain.noise_start, domain.noise_end, f"{name}.noise"))
    spans.sort()
    for (low, high, label), (next_low, _, next_label) in zip(spans, spans[1:]):
        assert low <= high, label
        assert high < next_low, f"{label} overlaps {next_label}"


def test_non_protected_tiers_never_touch_the_protected_range() -> None:
    low, high = PROTECTED_SEED_RANGE
    for name, domain in SEED_DOMAINS.items():
        if name == "protected":
            continue
        assert domain.scenario_end < low or domain.scenario_start > high
        assert domain.noise_end < low or domain.noise_start > high


def test_seed_assertions_accept_own_domain_and_reject_foreign_seeds() -> None:
    assert assert_seed_in_tier(70000, "holdout") == 70000
    assert assert_seed_in_tier(70500, "holdout", kind="noise") == 70500
    with pytest.raises(SeedDomainError):
        assert_seed_in_tier(60000, "holdout")
    with pytest.raises(SeedDomainError):
        assert_seed_in_tier(80000, "holdout")
    with pytest.raises(SeedDomainError):
        assert_seed_in_tier(70000, "holdout", kind="noise")
    with pytest.raises(SeedDomainError):
        assert_seed_in_tier(70000, "unknown_tier")


def test_historical_development_seeds_are_not_reissued() -> None:
    for retired in (50605, 54000, 54800, 54920, 54706):
        for name, domain in SEED_DOMAINS.items():
            assert not domain.contains_scenario(retired), (name, retired)
            assert not domain.contains_noise(retired), (name, retired)


# --------------------------------------------------------------------------
# Provenance stamping and tier mixing
# --------------------------------------------------------------------------


def test_provenance_stamp_records_tier_configuration_and_environment() -> None:
    configuration = {"protocol": "example", "seed": 70000}
    stamp = provenance_stamp(
        tier="ablations",
        campaign="example",
        configuration=configuration,
        seed_domain="holdout",
    )
    assert stamp["tier"] == "ablations"
    assert stamp["protected"] is False
    assert stamp["seed_domain"]["scenario_seeds"] == [70000, 70499]
    assert stamp["configuration_sha256"] == sha256_json(configuration)
    assert stamp["implementation_sha256"]
    assert stamp["environment"]["numpy"]


def test_dataset_tier_reads_stamps_and_classifies_legacy_protected() -> None:
    stamped = {"provenance": provenance_stamp(tier="replication", campaign="c")}
    assert dataset_tier(stamped) == "replication"
    legacy = {"protocol": "wp2_safety_manuscript_protected_v3"}
    assert dataset_tier(legacy) == "protected"
    with pytest.raises(ProvenanceMixingError):
        dataset_tier({"protocol": "something_else"})


def test_tables_cannot_combine_protected_and_new_results() -> None:
    protected = ("protected.json", {"protocol": "wp2_safety_manuscript_protected_v3"})
    replication = (
        "replication.json",
        {"provenance": provenance_stamp(tier="replication", campaign="c")},
    )
    assert assert_no_tier_mixing([protected], claim="table 2") == "protected"
    with pytest.raises(ProvenanceMixingError):
        assert_no_tier_mixing([protected, replication], claim="table 2")


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------


def test_protected_registry_exists_and_matches_disk() -> None:
    assert PROTECTED_REGISTRY.is_file()
    registry = json.loads(PROTECTED_REGISTRY.read_text(encoding="utf-8"))
    assert registry["entry_count"] == len(registry["entries"])
    assert registry["entry_count"] > 0
    assert registry["protected_seed_range"] == list(PROTECTED_SEED_RANGE)
    report = verify_protected_registry()
    assert report["missing"] == []
    assert report["modified"] == []


def test_registry_detects_a_modified_protected_artifact(tmp_path: Path) -> None:
    registry = json.loads(PROTECTED_REGISTRY.read_text(encoding="utf-8"))
    tampered = dict(registry)
    tampered["entries"] = [
        dict(entry, sha256="0" * 64) if index == 0 else entry
        for index, entry in enumerate(registry["entries"])
    ]
    path = tmp_path / "REGISTRY.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    report = verify_protected_registry(path)
    assert report["modified"] == [registry["entries"][0]["path"]]
