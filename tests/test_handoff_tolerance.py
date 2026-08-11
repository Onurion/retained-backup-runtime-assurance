"""The handoff alignment tolerance must be specified, audited and not tuned."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ma_isrl import (
    RobustSampledDataBounds,
    default_multi_uav_params,
    two_uav_crossing_scenario,
)
from ma_isrl.wp2_backup_plan import (
    build_aligned_coordinated_handoff,
    build_coordinated_backup_plan,
    build_finite_horizon_backup_plan,
)
from ma_revision.handoff_tolerance import (
    CERTIFICATE_ARITHMETIC_SLACK,
    IMPLEMENTED_ALIGNMENT_ATOL,
    TOLERANCE_SWEEP,
    AlignmentResidual,
    acceptance_table,
    alignment_residual,
    certificate_margins,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "experiments/sensitivity/handoff_tolerance_v1/summary.json"


@pytest.fixture(scope="module")
def handoff():
    bounds = RobustSampledDataBounds(
        position_error_inf=0.005,
        velocity_error_inf=0.01,
        process_acceleration_inf=0.03,
        sample_period=0.02,
    )
    scenario = two_uav_crossing_scenario()
    params = default_multi_uav_params(scenario.agent_count)
    measured = np.hstack([scenario.initial_positions, scenario.initial_velocities])
    previous = np.zeros((scenario.agent_count, 3))
    stopping = build_finite_horizon_backup_plan(
        measured, previous, scenario, params, bounds, maximum_steps=300
    )
    assert stopping.valid
    # Use the same cohort and route-target construction as the execution loop:
    # the first deterministic cohort is active and every agent aims at its next
    # route waypoint. Making every agent active at once is not a configuration
    # the architecture ever produces.
    from ma_isrl.multi_uav import coordinated_route_cohorts

    cohorts = coordinated_route_cohorts(scenario)
    active = np.zeros(scenario.agent_count, dtype=bool)
    active[list(cohorts[0])] = True
    targets = np.array(
        [
            scenario.waypoints[agent][0]
            if scenario.waypoints[agent]
            else scenario.goal_positions[agent]
            for agent in range(scenario.agent_count)
        ]
    )
    source = build_coordinated_backup_plan(
        measured,
        previous,
        stopping.action(0, measured),
        targets,
        active,
        scenario,
        params,
        bounds,
        mission_prefix_steps=25,
        maximum_steps=300,
        braking_gain=3.0,
        terminal_guidance_slack=0.02,
    )
    assert source.valid, source.reason
    return build_aligned_coordinated_handoff(
        source,
        25,
        targets,
        active,
        scenario,
        params,
        bounds,
        mission_prefix_steps=25,
        maximum_steps=300,
        braking_gain=3.0,
        terminal_guidance_slack=0.02,
    )


def test_the_documented_tolerance_matches_the_source() -> None:
    source = (ROOT / "src/ma_isrl/wp2_backup_plan.py").read_text(encoding="utf-8")
    block = source[source.index("class CertifiedBackupHandoff") :]
    block = block[: block.index("class MeasurementConditionedTubeReset")]
    assert "atol=1e-12" in block
    assert "rtol=0.0" in block
    assert IMPLEMENTED_ALIGNMENT_ATOL == 1e-12
    assert CERTIFICATE_ARITHMETIC_SLACK == 1e-10
    assert CERTIFICATE_ARITHMETIC_SLACK != IMPLEMENTED_ALIGNMENT_ATOL


def test_a_constructed_handoff_is_exactly_aligned(handoff) -> None:
    residual = alignment_residual(handoff)
    assert residual.state_inf == 0.0
    assert residual.radii_inf == 0.0
    assert residual.action_inf == 0.0
    assert handoff.valid


def test_acceptance_is_invariant_across_the_whole_tolerance_sweep(handoff) -> None:
    """Exact alignment means the certificate does not depend on the tolerance."""

    residual = alignment_residual(handoff)
    rows = acceptance_table([residual], TOLERANCE_SWEEP)
    assert {row["accepted"] for row in rows} == {1}
    assert residual.accepted_at(0.0)  # accepted even under exact equality


def test_a_misaligned_handoff_is_rejected_below_its_own_magnitude() -> None:
    residual = AlignmentResidual(state_inf=1e-9, radii_inf=0.0, action_inf=0.0)
    assert not residual.accepted_at(1e-12)
    assert not residual.accepted_at(1e-10)
    assert residual.accepted_at(1e-8)
    rows = {row["alignment_atol"]: row for row in acceptance_table([residual])}
    assert rows[1e-12]["false_rejection_indicator"] is True
    assert rows[1e-8]["rejected"] == 0


def test_certificate_margins_are_reported_for_a_valid_plan(handoff) -> None:
    margins = certificate_margins(handoff.replacement_plan)
    assert margins["valid"] is True
    assert margins["horizon_steps"] > 0
    for key in (
        "minimum_pairwise_clearance_m",
        "minimum_velocity_clearance_mps",
        "minimum_action_clearance_mps2",
        "minimum_slew_clearance_mps2",
    ):
        assert np.isfinite(margins[key])


@pytest.mark.skipif(not REPORT.is_file(), reason="sensitivity campaign not run")
def test_recorded_sensitivity_shows_exact_alignment_and_graceful_degradation() -> None:
    summary = json.loads(REPORT.read_text(encoding="utf-8"))
    observed = summary["observed"]
    assert observed["handoffs_constructed"] > 0
    assert observed["worst_observed_residual"] == 0.0
    assert observed["exactly_aligned_fraction"] == 1.0
    for row in summary["acceptance_by_tolerance"]:
        assert row["rejected"] == 0
        assert row["false_rejection_indicator"] is False
    # Every perturbed replacement must still certify, and the pairwise margin
    # must degrade no faster than the injected perturbation.
    for row in summary["perturbation_sensitivity"]:
        assert row["replacement_valid"] is True
        delta = row["perturbation_m_and_mps2"]
        if "margin_delta" in row and delta > 0.0:
            change = abs(row["margin_delta"]["minimum_pairwise_clearance_m"])
            assert change <= 10.0 * delta
