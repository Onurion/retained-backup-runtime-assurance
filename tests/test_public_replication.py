"""The replication must be an honest replication, with verifiable raw artifacts.

Three failure modes these tests guard against:

* a replication that silently drifts from the campaign it replicates;
* a replication that consumes protected or holdout seeds;
* a "trajectory archive" that cannot actually be used to recheck a claim.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ma_revision.provenance import SEED_DOMAINS, SeedDomainError
from ma_revision.replication import (
    ARCHIVED_ARRAYS,
    CONDITION_LABELS,
    PRIMARY_CONDITIONS,
    archive_trajectory,
    condition_kwargs,
    load_protected_conditions,
    recompute_from_trajectory,
    verify_archive,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = (
    ROOT / "configs/ma_isrl/wp2_coordinated_backup/public_replication_v1.json"
)
CAMPAIGN = ROOT / "experiments/replication/public_replication_v1"


def _runner():
    spec = importlib.util.spec_from_file_location(
        "_run_public_replication", ROOT / "run_public_replication.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Fidelity to the campaign being replicated
# --------------------------------------------------------------------------


def test_conditions_come_verbatim_from_the_protected_runner(config: dict) -> None:
    """Reimplementing the conditions would let the replication drift silently."""

    protected = load_protected_conditions()
    controller = config["controller"]
    for condition in PRIMARY_CONDITIONS:
        safety, legacy, kwargs = condition_kwargs(protected, condition, controller)
        expected = protected._condition_kwargs(condition, {"controller": controller})
        assert (safety, legacy, kwargs) == expected


def test_the_five_primary_conditions_match_the_protected_campaign(config: dict) -> None:
    assert list(config["conditions"]) == list(PRIMARY_CONDITIONS)
    assert set(CONDITION_LABELS) == set(PRIMARY_CONDITIONS)
    protected_analysis = json.loads(
        (
            ROOT
            / "results/ma_isrl/wp2/manuscript_protected_v3/manuscript_package/manuscript_analysis.json"
        ).read_text(encoding="utf-8")
    )
    recorded = {item["condition"] for item in protected_analysis["conditions"]}
    assert recorded == set(PRIMARY_CONDITIONS)


def test_only_the_seeds_differ_from_the_protected_campaign(config: dict) -> None:
    relationship = config["relationship_to_protected"]
    assert relationship["protected_is_rerun"] is False
    assert relationship["controller_settings"] == "identical"
    assert relationship["uncertainty"] == "identical"
    assert relationship["durations"] == "identical"
    assert "seeds" in relationship["only_difference"]
    protected_durations = {2: 35.0, 4: 50.0, 6: 75.0, 8: 100.0}
    for block in config["randomized_blocks"]:
        assert block["duration_seconds"] == protected_durations[int(block["agents"])]


def test_the_proposed_condition_is_the_deployed_controller(config: dict) -> None:
    protected = load_protected_conditions()
    _, _, kwargs = condition_kwargs(protected, "P", config["controller"])
    assert kwargs["coordinated_incremental_planner_enabled"] is True
    assert kwargs["coordinated_measurement_tube_reset_enabled"] is True
    assert kwargs["coordinated_planner_expansion_quota"] == 16


def test_the_nominal_condition_actually_disables_safety(config: dict) -> None:
    protected = load_protected_conditions()
    safety, _, kwargs = condition_kwargs(protected, "N", config["controller"])
    assert safety is False
    assert kwargs == {}


# --------------------------------------------------------------------------
# Seed hygiene
# --------------------------------------------------------------------------


def test_replication_seeds_avoid_every_other_tier(config: dict) -> None:
    replication = SEED_DOMAINS["replication"]
    for name in ("protected", "holdout", "ablations", "sensitivity", "scaling"):
        other = SEED_DOMAINS[name]
        for block in config["randomized_blocks"]:
            for seed in range(
                int(block["scenario_seed_start"]), int(block["scenario_seed_end"]) + 1
            ):
                noise = seed + int(block["noise_seed_offset"])
                assert replication.contains_scenario(seed)
                assert replication.contains_noise(noise)
                assert not other.contains_scenario(seed)
                assert not other.contains_noise(noise)


def test_runner_refuses_a_seed_outside_the_replication_domain(config: dict) -> None:
    module = _runner()
    tampered = json.loads(json.dumps(config))
    tampered["randomized_blocks"][0]["scenario_seed_start"] = 60000
    tampered["randomized_blocks"][0]["scenario_seed_end"] = 60009
    with pytest.raises(SeedDomainError):
        module.expand_cases(tampered)


def test_the_harness_smoke_uses_development_seeds_only() -> None:
    """Debugging the harness must not consume replication seeds."""

    module = _runner()
    development = SEED_DOMAINS["development"]
    replication = SEED_DOMAINS["replication"]
    for spec in module._smoke_cases():
        assert development.contains_scenario(spec.scenario_seed)
        assert development.contains_noise(spec.noise_seed)
        assert not replication.contains_scenario(spec.scenario_seed)


def test_runner_expansion_matches_the_frozen_counts(config: dict) -> None:
    module = _runner()
    validation = module.validate(config)
    assert len(validation["cases"]) == config["expected_counts"]["cases"]
    assert validation["expected_rows"] == config["expected_counts"]["rows"]
    assert "verbatim" in validation["conditions_source"]


def test_configuration_is_frozen_and_forbids_post_hoc_tuning(config: dict) -> None:
    assert config["configuration_status"] == "frozen_before_execution"
    assert "No parameter is adjusted after any replication row has run" in (
        config["tuning_policy"]
    )
    assert config["preflight"]["rejected_cases_are_reported_not_replaced"] is True


# --------------------------------------------------------------------------
# The trajectory archive must actually support rechecking a claim
# --------------------------------------------------------------------------


class _FakeResult:
    """Minimal stand-in with the arrays the archive requires."""

    def __init__(self, steps: int = 40, agents: int = 2) -> None:
        rng = np.random.default_rng(0)
        self.states = np.zeros((steps, agents, 6))
        # two vehicles held 3 m apart on the x axis: separation is unambiguous
        self.states[:, 0, 0] = -1.5
        self.states[:, 1, 0] = +1.5
        self.measured_states = self.states + 1e-3 * rng.standard_normal(
            (steps, agents, 6)
        )
        self.actions_applied = 0.5 * rng.standard_normal((steps, agents, 3))
        self.pairwise_barriers = np.ones((steps, 1))
        self.obstacle_barriers = np.ones((steps, agents))
        self.safety_solve_ms = rng.uniform(0.5, 2.0, size=steps)
        self.backup_plan_build_ms = np.zeros(steps)
        self.backup_plan_available = np.ones(steps, dtype=bool)
        self.safety_fallback = np.zeros(steps, dtype=bool)
        self.safety_deadline_miss = np.zeros(steps, dtype=bool)
        self.mission_action_admitted = np.ones(steps, dtype=bool)
        self.mission_action_plan_certified = np.ones(steps, dtype=bool)


def test_archive_contains_every_declared_array(tmp_path: Path) -> None:
    entry = archive_trajectory(
        _FakeResult(),
        tmp_path / "case__P.npz",
        case_id="case",
        condition="P",
        relative_to=tmp_path,
    )
    assert entry.bytes > 0
    assert entry.control_samples == 40
    assert entry.agents == 2
    with np.load(tmp_path / "case__P.npz") as archive:
        assert set(ARCHIVED_ARRAYS) <= set(archive.files)


def test_archive_integrity_check_detects_tampering(tmp_path: Path) -> None:
    path = tmp_path / "case__P.npz"
    entry = archive_trajectory(
        _FakeResult(), path, case_id="case", condition="P", relative_to=tmp_path
    ).as_dict()
    assert verify_archive(path, entry) == []
    path.write_bytes(path.read_bytes() + b"\x00")
    problems = verify_archive(path, entry)
    assert any("sha256" in problem for problem in problems)


def test_safety_claim_is_recomputable_from_the_archive_alone(tmp_path: Path) -> None:
    """The whole point: recheck separation without trusting reported metrics."""

    path = tmp_path / "case__P.npz"
    archive_trajectory(
        _FakeResult(), path, case_id="case", condition="P", relative_to=tmp_path
    )
    recomputed = recompute_from_trajectory(path, minimum_separation=0.75)
    assert recomputed["minimum_true_pairwise_distance_m"] == pytest.approx(3.0, abs=1e-5)
    assert recomputed["pairwise_separation_respected"] is True
    assert recomputed["retained_continuation_always_available"] is True
    assert recomputed["uncertified_fallback_samples"] == 0

    violating = recompute_from_trajectory(path, minimum_separation=5.0)
    assert violating["pairwise_separation_respected"] is False


def test_recomputation_detects_an_obstacle_incursion(tmp_path: Path) -> None:
    path = tmp_path / "case__P.npz"
    archive_trajectory(
        _FakeResult(), path, case_id="case", condition="P", relative_to=tmp_path
    )
    obstacles = [{"center": [-1.5, 0.0, 0.0], "effective_radius": 1.0}]
    recomputed = recompute_from_trajectory(
        path, minimum_separation=0.75, obstacles=obstacles
    )
    assert recomputed["obstacle_separation_respected"] is False
    assert recomputed["minimum_true_obstacle_clearance_m"] < 0.0


# --------------------------------------------------------------------------
# Executed-campaign checks
# --------------------------------------------------------------------------


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="replication not analysed"
)
def test_protected_and_replication_are_never_pooled() -> None:
    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    comparison = analysis["protected_comparison"]
    assert comparison["pooling"] == "none"
    assert "never combined" in comparison["note"]
    for item in comparison.get("conditions", []):
        # the two campaigns keep separate denominators
        assert item["protected"]["cases"] != item["replication"]["cases"]
        for side in ("protected", "replication"):
            assert item[side]["safe_plus_goal"] <= item[side]["cases"]


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="replication not analysed"
)
def test_recorded_replication_recomputes_from_raw_data() -> None:
    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    verification = analysis["trajectory_verification"]
    assert verification["manifest_present"] is True
    assert verification["integrity_problems"] == []
    if not verification["recomputed_rows"]:
        return

    # The recomputation must agree with the reported metrics case for case.
    assert verification["recomputation_disagreements"] == []

    by_condition = verification["by_condition"]
    # The proposed architecture's safety claim must survive being recomputed
    # from the archived true state rather than read from reported metrics.
    proposed = by_condition["P"]
    assert proposed["pairwise_respected"] == proposed["checked"]
    assert proposed["obstacle_respected"] == proposed["checked"]

    # The aggregate is deliberately *not* 100%: the nominal condition runs with
    # its safety filter disabled, so recomputed violations there are the check
    # working. Asserting a clean aggregate would hide a broken recomputation.
    nominal = by_condition["N"]
    assert nominal["pairwise_respected"] < nominal["checked"], (
        "the nominal condition has no safety filter; if the recomputation finds "
        "no violation there, it is not actually reading the trajectories"
    )
