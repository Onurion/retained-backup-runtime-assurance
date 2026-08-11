"""The 6-DoF harness must be a fair test, not a rigged one.

A software substitute for hardware is only worth anything if it cannot be
accused of manufacturing its own conclusion. Three properties carry that here:
the airframe model must be physically consistent, the harness must reproduce
certified behaviour when given the plant the certificate assumes, and an
airframe limitation must never be recorded as a certificate failure.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ma_revision.sitl import (
    CALIBRATION_JERKS,
    DIVERGENCE_TILT_RAD,
    GRAVITY,
    MultirotorParams,
    Perturbation,
    SITL_OUTCOMES,
    VehicleState,
    classify,
    desired_attitude,
    hat,
    identify_attitude_time_constant,
    orthonormalise,
    reference_acceleration,
    step_vehicle,
    vee,
)

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "experiments/validation/sitl_validation_v1"


@pytest.fixture(scope="module")
def airframe() -> MultirotorParams:
    return MultirotorParams()


def _runner():
    spec = importlib.util.spec_from_file_location(
        "_run_sitl", ROOT / "run_sitl_validation.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# Rigid-body algebra
# --------------------------------------------------------------------------


def test_hat_and_vee_are_inverse() -> None:
    vector = np.array([0.3, -1.2, 0.7])
    np.testing.assert_allclose(vee(hat(vector)), vector)


def test_hat_produces_a_cross_product() -> None:
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([-0.5, 0.25, 2.0])
    np.testing.assert_allclose(hat(a) @ b, np.cross(a, b))


def test_orthonormalise_returns_a_rotation() -> None:
    drifted = np.eye(3) + 0.05 * np.random.default_rng(0).standard_normal((3, 3))
    rotation = orthonormalise(drifted)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_desired_attitude_points_thrust_along_the_demand(airframe) -> None:
    demand = np.array([1.0, -2.0, 0.5])
    force, rotation = desired_attitude(demand, airframe)
    expected = airframe.mass * (demand + GRAVITY * np.array([0.0, 0.0, 1.0]))
    np.testing.assert_allclose(force, expected)
    # body z of the desired attitude is the unit demanded force
    np.testing.assert_allclose(rotation[:, 2], expected / np.linalg.norm(expected), atol=1e-12)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)


def test_desired_attitude_survives_a_degenerate_heading(airframe) -> None:
    """A demand parallel to the yaw reference must not produce a singular frame."""

    _, rotation = desired_attitude(np.array([5.0, 0.0, -GRAVITY]), airframe)
    assert np.all(np.isfinite(rotation))
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-9)


# --------------------------------------------------------------------------
# Physical consistency
# --------------------------------------------------------------------------


def test_hover_is_an_equilibrium(airframe) -> None:
    """Zero demanded acceleration must not move the vehicle."""

    state = VehicleState.hovering(np.zeros(3), np.zeros(3))
    for _ in range(50):
        state, achieved, _ = step_vehicle(state, np.zeros(3), 0.02, airframe)
    np.testing.assert_allclose(state.position, np.zeros(3), atol=1e-9)
    np.testing.assert_allclose(state.velocity, np.zeros(3), atol=1e-9)
    np.testing.assert_allclose(achieved, np.zeros(3), atol=1e-9)


def test_a_constant_demand_is_eventually_tracked(airframe) -> None:
    """Steady state must be exact; only the transient is attitude limited."""

    state = VehicleState.hovering(np.zeros(3), np.zeros(3))
    demand = np.array([1.0, 0.0, 0.0])
    for _ in range(60):
        state, achieved, _ = step_vehicle(state, demand, 0.02, airframe)
    assert np.linalg.norm(achieved - demand) < 1e-2


def test_lateral_acceleration_requires_tilt(airframe) -> None:
    """The mechanism the whole experiment is about."""

    state = VehicleState.hovering(np.zeros(3), np.zeros(3))
    state, achieved, _ = step_vehicle(state, np.array([2.0, 0.0, 0.0]), 0.02, airframe)
    # one sample is nowhere near enough to deliver 2 m/s^2 laterally
    assert achieved[0] < 0.5
    assert state.tilt_angle() > 0.0


def test_a_heavier_plant_accelerates_less(airframe) -> None:
    """Mismatch must actually perturb the plant, not be cosmetic."""

    demand = np.array([0.0, 0.0, 1.0])
    light = VehicleState.hovering(np.zeros(3), np.zeros(3))
    heavy = VehicleState.hovering(np.zeros(3), np.zeros(3))
    for _ in range(10):
        light, light_achieved, _ = step_vehicle(light, demand, 0.02, airframe)
        heavy, heavy_achieved, _ = step_vehicle(
            heavy, demand, 0.02, airframe, Perturbation(mass_scale=1.30)
        )
    assert heavy_achieved[2] < light_achieved[2]


def test_reference_acceleration_matches_the_frozen_plant() -> None:
    """The signal being tracked must be the frozen simulator's own dynamics."""

    from ma_isrl.single_uav import uav_dynamics
    from ma_revision.campaign import load_runtime

    runtime = load_runtime()
    params = runtime["default_multi_uav_params"](2)[0]
    state = np.array([1.0, 2.0, 3.0, 0.4, -0.2, 0.1])
    command = np.array([0.3, -0.1, 0.2])
    expected = uav_dynamics(state, command, params)[3:]
    np.testing.assert_allclose(
        reference_acceleration(command, state[3:], params), expected
    )


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------


def test_calibration_recovers_a_positive_time_constant(airframe) -> None:
    calibration = identify_attitude_time_constant(airframe)
    tau = calibration["attitude_time_constant_s"]
    assert 0.0 < tau < 1.0
    assert calibration["max_fit_residual_mps2"] < 0.1 * max(
        calibration["steady_deficits_mps2"]
    )


def test_calibration_uses_only_low_jerk_ramps() -> None:
    """High-jerk ramps saturate the attitude loop and would bias tau downwards."""

    assert max(CALIBRATION_JERKS) <= 4.0


def test_the_deficit_grows_with_jerk(airframe) -> None:
    calibration = identify_attitude_time_constant(airframe)
    deficits = calibration["steady_deficits_mps2"]
    assert deficits == sorted(deficits)


# --------------------------------------------------------------------------
# Classification never blames the wrong component
# --------------------------------------------------------------------------


def test_a_tube_exit_is_not_a_safety_violation() -> None:
    record = {
        "plan_valid": True,
        "tube_exit_step": 5,
        "minimum_pairwise_separation_margin": 2.0,
        "minimum_obstacle_margin": 1.0,
        "max_tilt_rad": 0.05,
    }
    assert classify(record) == "tube_exit"


def test_an_attitude_divergence_is_not_a_certificate_failure() -> None:
    record = {
        "plan_valid": True,
        "tube_exit_step": None,
        "max_tilt_rad": DIVERGENCE_TILT_RAD + 0.1,
        "minimum_pairwise_separation_margin": -1.0,
        "minimum_obstacle_margin": 1.0,
    }
    assert classify(record) == "attitude_diverged"


def test_a_genuine_separation_loss_is_reported() -> None:
    record = {
        "plan_valid": True,
        "tube_exit_step": None,
        "max_tilt_rad": 0.1,
        "minimum_pairwise_separation_margin": -0.01,
        "minimum_obstacle_margin": 1.0,
    }
    assert classify(record) == "separation_violated"


def test_every_classification_is_declared() -> None:
    produced = {
        classify({"plan_valid": False}),
        classify({"plan_valid": True, "tube_exit_step": 3, "max_tilt_rad": 0.0,
                  "minimum_pairwise_separation_margin": 1.0,
                  "minimum_obstacle_margin": 1.0}),
        classify({"plan_valid": True, "tube_exit_step": None, "max_tilt_rad": 0.0,
                  "minimum_pairwise_separation_margin": 1.0,
                  "minimum_obstacle_margin": 1.0}),
    }
    assert produced <= set(SITL_OUTCOMES)


# --------------------------------------------------------------------------
# Design
# --------------------------------------------------------------------------


def test_the_campaign_has_a_certified_plant_control() -> None:
    """Without this control a 6-DoF failure could be a harness bug."""

    module = _runner()
    names = [name for name, _, _ in module.CONDITIONS]
    assert "di_nominal" in names
    control = next(c for c in module.CONDITIONS if c[0] == "di_nominal")
    assert control[1] == "double_integrator"
    assert control[2].is_nominal


def test_perturbations_vary_one_factor_at_a_time() -> None:
    module = _runner()
    baseline = Perturbation().as_dict()
    for name, _plant, perturbation in module.CONDITIONS:
        if perturbation.is_nominal:
            continue
        differing = [
            key for key, value in perturbation.as_dict().items()
            if value != baseline[key]
        ]
        assert len(differing) == 1, f"{name} varies {differing}"


def test_the_campaign_covers_two_to_eight_vehicles() -> None:
    module = _runner()
    assert {spec.agents for spec in module.cases()} == {2, 4, 6, 8}


def test_the_claim_boundary_denies_hardware_validation() -> None:
    module = _runner()
    boundary = module.validate()["claim_boundary"].lower()
    assert "not hardware validation" in boundary


# --------------------------------------------------------------------------
# Executed campaign
# --------------------------------------------------------------------------


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="SITL campaign not analysed"
)
def test_recorded_control_completed_every_case() -> None:
    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    assert analysis["control_is_clean"], (
        "the certified-plant control did not complete every case; the harness "
        "itself is suspect and no perturbation result may be read"
    )


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="SITL campaign not analysed"
)
def test_recorded_airframe_gap_is_reported_not_hidden() -> None:
    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    gap = analysis["abstraction_gap"]
    assert gap["ratio_to_declared_bound"]["median"] > 1.0, (
        "the airframe gap should be reported as measured"
    )
    assert gap["safety_margin_preserved"] is True


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="SITL campaign not analysed"
)
def test_recorded_condition_counts_are_consistent() -> None:
    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    for name, entry in analysis["conditions"].items():
        assert entry["completed"] <= entry["executed"] <= entry["attempted"], name
        assert sum(entry["outcomes"].values()) == entry["attempted"], name
