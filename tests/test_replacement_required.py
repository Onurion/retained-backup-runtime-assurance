"""Protocol and mechanism checks for the replacement-required ablation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ma_isrl import (
    IncrementalCoordinatedHandoffBuilder,
)
from ma_revision.campaign import bounds_from, load_runtime
from ma_revision.provenance import SEED_DOMAINS, is_protected
from ma_revision.replacement_required import (
    ARMS,
    build_staged_case,
    matched_retention_arms,
    replacement_is_aligned,
)

import run_replacement_required as campaign

ROOT = Path(__file__).resolve().parents[1]


def _config() -> dict:
    return json.loads(campaign.CONFIG_PATH.read_text(encoding="utf-8"))


def _bounds():
    config = _config()
    uncertainty = dict(config["uncertainty"])
    uncertainty["sample_period_seconds"] = config["sample_period_seconds"]
    return bounds_from(load_runtime(), uncertainty)


def test_seed_band_is_disjoint_and_output_is_not_protected() -> None:
    domain = SEED_DOMAINS["replacement_ablation"]
    for name, other in SEED_DOMAINS.items():
        if name == "replacement_ablation":
            continue
        assert domain.scenario_end < other.scenario_start or (
            domain.scenario_start > other.scenario_end
        )
        assert domain.noise_end < other.noise_start or (
            domain.noise_start > other.noise_end
        )
    assert not is_protected(
        ROOT / "experiments/ablations/replacement_required_v1"
    )


def test_matched_arms_differ_only_in_retention() -> None:
    assert matched_retention_arms()
    first = ARMS["retained_replacement"]
    second = ARMS["solve_dependent"]
    assert first["install_candidate"] == second["install_candidate"]


def test_protocol_dry_run_is_valid() -> None:
    result = campaign.validate()
    assert result["status"] == "valid"
    assert result["cases"] == 8
    assert result["rows"] == 24
    assert result["protected_paths_read_for_design"] == []
    assert result["protected_paths_written"] == []


def test_initial_plan_cannot_complete_released_goal() -> None:
    config = _config()
    case = build_staged_case(85000, 85500, 2)
    _, _, source = campaign._build_initial_plan(
        case, _bounds(), config["controller"]
    )
    assert source.valid
    distance = np.max(
        np.linalg.norm(
            source.center_states[-1, :, :3] - case.scenario.goal_positions,
            axis=1,
        )
    )
    assert distance > config["controller"]["goal_tolerance_m"]


def test_candidate_completes_before_handoff_and_is_exactly_aligned() -> None:
    config = _config()
    control = config["controller"]
    case = build_staged_case(85000, 85500, 2)
    bounds = _bounds()
    _, _, source = campaign._build_initial_plan(case, bounds, control)
    active = np.ones(case.agent_count, dtype=bool)
    builder = IncrementalCoordinatedHandoffBuilder(
        source,
        control["handoff_step"],
        case.scenario.goal_positions,
        active,
        1,
        case.scenario,
        case.params,
        bounds,
        mission_prefix_steps=control["replacement_prefix_steps"],
        maximum_steps=control["maximum_plan_steps"],
        expansion_quota=control["expansion_quota_per_sample"],
        braking_gain=control["braking_gain"],
        terminal_guidance_slack=control["terminal_guidance_slack_m"],
    )
    available_calls = control["handoff_step"] - control["goal_release_step"]
    for _ in range(available_calls):
        if builder.complete:
            break
        builder.advance()
    assert builder.complete and builder.valid
    assert replacement_is_aligned(source, builder.handoff)


def test_single_case_preserves_unfavorable_controls() -> None:
    config = _config()
    case = build_staged_case(85000, 85500, 2)
    bounds = _bounds()
    retained, _ = campaign.run_arm(
        case, bounds, config["controller"], "retained_replacement"
    )
    dependent, _ = campaign.run_arm(
        case, bounds, config["controller"], "solve_dependent"
    )
    withheld, _ = campaign.run_arm(
        case, bounds, config["controller"], "retained_no_replacement"
    )
    assert retained["installed_replacements"] == 1
    assert retained["candidate_aligned"] is True
    assert retained["completed_released_mission"] is True
    assert dependent["outcome"] == "lost_certified_command"
    assert dependent["lost_command_step"] == config["controller"][
        "later_unavailability_step"
    ]
    assert withheld["outcome"] == "safe_intermediate_hover"
    assert withheld["completed_released_mission"] is False
    assert retained["minimum_pairwise_distance_m"] >= retained[
        "required_pairwise_distance_m"
    ]
    assert retained["maximum_action_limit_ratio"] <= 1.0 + 1e-9
    assert retained["maximum_slew_limit_ratio"] <= 1.0 + 1e-9

