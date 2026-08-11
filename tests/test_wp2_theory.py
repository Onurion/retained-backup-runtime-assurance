from __future__ import annotations

import numpy as np
import pytest

from ma_isrl.multi_uav import (
    CentralizedHOCBFFilter,
    MultiUAVNoise,
    simulate_multi_uav,
    two_uav_crossing_scenario,
)
from ma_isrl.single_uav import UAVParams
from ma_isrl.wp2_theory import (
    RobustSampledDataBounds,
    certify_pointwise_rate_feasibility,
    pairwise_sampled_data_margin,
    rate_limited_action_bounds,
    robust_h_psi1_lower_bounds,
    velocity_sampled_data_margin,
)


def _phi(
    relative_position: np.ndarray,
    relative_velocity: np.ndarray,
    relative_acceleration: np.ndarray,
    safety_distance: float,
    alpha_1: float,
    alpha_2: float,
) -> float:
    h = float(relative_position @ relative_position - safety_distance**2)
    h_dot = 2.0 * float(relative_position @ relative_velocity)
    return float(
        2.0 * (relative_velocity @ relative_velocity)
        + 2.0 * (relative_position @ relative_acceleration)
        + (alpha_1 + alpha_2) * h_dot
        + alpha_1 * alpha_2 * h
    )


def _nominal_acceleration(
    params: UAVParams, velocity: np.ndarray, action: np.ndarray
) -> np.ndarray:
    return (
        -params.actual_drag * velocity
        + params.wind_acceleration
        + params.control_effectiveness * action
    )


def test_robust_h_and_psi1_are_true_lower_bounds() -> None:
    rng = np.random.default_rng(10)
    position_error = 0.04
    velocity_error = 0.03
    for _ in range(500):
        measured_position = rng.normal(size=3)
        measured_position *= rng.uniform(0.8, 3.0) / np.linalg.norm(measured_position)
        measured_velocity = rng.uniform(-1.0, 1.0, size=3)
        position_delta = rng.normal(size=3)
        position_delta *= rng.uniform(0.0, position_error) / np.linalg.norm(position_delta)
        velocity_delta = rng.normal(size=3)
        velocity_delta *= rng.uniform(0.0, velocity_error) / np.linalg.norm(velocity_delta)
        true_position = measured_position - position_delta
        true_velocity = measured_velocity - velocity_delta
        h_lower, psi_lower = robust_h_psi1_lower_bounds(
            measured_position,
            measured_velocity,
            0.75,
            position_error,
            velocity_error,
            alpha_1=2.0,
        )
        true_h = float(true_position @ true_position - 0.75**2)
        true_psi = 2.0 * float(true_position @ true_velocity) + 2.0 * true_h
        assert true_h >= h_lower - 1e-12
        assert true_psi >= psi_lower - 1e-12


def test_pairwise_margin_bounds_sampled_measurement_and_process_error() -> None:
    rng = np.random.default_rng(11)
    first = UAVParams()
    second = UAVParams(
        actual_drag=np.array([0.19, 0.24, 0.21]),
        control_effectiveness=np.array([1.02, 0.91, 0.96]),
        wind_acceleration=np.array([-0.05, 0.07, -0.02]),
    )
    bounds = RobustSampledDataBounds()
    alpha_1 = 2.0
    alpha_2 = 2.5
    for _ in range(500):
        measured_positions = rng.uniform(-2.5, 2.5, size=(2, 3))
        measured_velocities = rng.uniform(-1.5, 1.5, size=(2, 3))
        actions = np.vstack(
            [
                rng.uniform(-item.acceleration_limit, item.acceleration_limit)
                for item in (first, second)
            ]
        )
        position_errors = rng.uniform(
            -bounds.position_error_inf,
            bounds.position_error_inf,
            size=(2, 3),
        )
        velocity_errors = rng.uniform(
            -bounds.velocity_error_inf,
            bounds.velocity_error_inf,
            size=(2, 3),
        )
        process = rng.uniform(
            -bounds.process_acceleration_inf,
            bounds.process_acceleration_inf,
            size=(2, 3),
        )
        true_positions = measured_positions - position_errors
        true_velocities = measured_velocities - velocity_errors
        measured_r = measured_positions[0] - measured_positions[1]
        measured_w = measured_velocities[0] - measured_velocities[1]
        true_r = true_positions[0] - true_positions[1]
        true_w = true_velocities[0] - true_velocities[1]
        measured_a = _nominal_acceleration(
            first, measured_velocities[0], actions[0]
        ) - _nominal_acceleration(second, measured_velocities[1], actions[1])
        true_a = (
            _nominal_acceleration(first, true_velocities[0], actions[0])
            + process[0]
            - _nominal_acceleration(second, true_velocities[1], actions[1])
            - process[1]
        )
        measured_phi = _phi(
            measured_r, measured_w, measured_a, 0.75, alpha_1, alpha_2
        )
        true_phi = _phi(true_r, true_w, true_a, 0.75, alpha_1, alpha_2)
        margin = pairwise_sampled_data_margin(
            measured_r,
            measured_w,
            first,
            second,
            bounds,
            alpha_1=alpha_1,
            alpha_2=alpha_2,
        )
        assert true_phi >= measured_phi - margin.measurement - margin.process - 1e-10


def test_pairwise_total_margin_covers_one_zero_order_hold_interval() -> None:
    rng = np.random.default_rng(12)
    first = UAVParams()
    second = UAVParams(
        actual_drag=np.array([0.20, 0.23, 0.19]),
        control_effectiveness=np.array([0.97, 0.94, 1.01]),
        wind_acceleration=np.array([-0.06, 0.04, 0.03]),
    )
    bounds = RobustSampledDataBounds()
    alpha_1 = 2.0
    alpha_2 = 2.5
    integration_step = bounds.sample_period / 100.0
    for _ in range(30):
        measured_positions = rng.uniform(-2.0, 2.0, size=(2, 3))
        measured_velocities = rng.uniform(-1.0, 1.0, size=(2, 3))
        actions = np.vstack(
            [
                rng.uniform(-item.acceleration_limit, item.acceleration_limit)
                for item in (first, second)
            ]
        )
        position_errors = rng.uniform(
            -bounds.position_error_inf,
            bounds.position_error_inf,
            size=(2, 3),
        )
        velocity_errors = rng.uniform(
            -bounds.velocity_error_inf,
            bounds.velocity_error_inf,
            size=(2, 3),
        )
        process = rng.uniform(
            -bounds.process_acceleration_inf,
            bounds.process_acceleration_inf,
            size=(2, 3),
        )
        positions = measured_positions - position_errors
        velocities = measured_velocities - velocity_errors
        measured_r = measured_positions[0] - measured_positions[1]
        measured_w = measured_velocities[0] - measured_velocities[1]
        measured_a = _nominal_acceleration(
            first, measured_velocities[0], actions[0]
        ) - _nominal_acceleration(second, measured_velocities[1], actions[1])
        measured_phi = _phi(
            measured_r, measured_w, measured_a, 0.75, alpha_1, alpha_2
        )
        margin = pairwise_sampled_data_margin(
            measured_r,
            measured_w,
            first,
            second,
            bounds,
            alpha_1=alpha_1,
            alpha_2=alpha_2,
        )
        for _ in range(101):
            relative_position = positions[0] - positions[1]
            relative_velocity = velocities[0] - velocities[1]
            accelerations = np.vstack(
                [
                    _nominal_acceleration(item, velocities[index], actions[index])
                    + process[index]
                    for index, item in enumerate((first, second))
                ]
            )
            true_phi = _phi(
                relative_position,
                relative_velocity,
                accelerations[0] - accelerations[1],
                0.75,
                alpha_1,
                alpha_2,
            )
            assert true_phi >= measured_phi - margin.total - 1e-8
            positions = positions + integration_step * velocities
            velocities = velocities + integration_step * accelerations


def test_rate_feasibility_certificate_respects_dynamic_action_box() -> None:
    params = (UAVParams(), UAVParams())
    previous = np.zeros((2, 3))
    matrix = np.zeros((1, 6))
    matrix[0, 0] = 1.0

    feasible = certify_pointwise_rate_feasibility(
        matrix,
        np.array([0.1]),
        np.array([0.0]),
        previous,
        params,
        0.02,
    )
    assert feasible.feasible
    assert feasible.maximum_minimum_residual >= 0.1 - 1e-10
    assert np.all(feasible.witness_action >= feasible.action_lower - 1e-12)
    assert np.all(feasible.witness_action <= feasible.action_upper + 1e-12)

    infeasible = certify_pointwise_rate_feasibility(
        matrix,
        np.array([0.3]),
        np.array([0.0]),
        previous,
        params,
        0.02,
    )
    assert not infeasible.feasible
    assert infeasible.maximum_minimum_residual <= -0.1 + 1e-10


def test_velocity_margin_covers_measurement_process_and_hold_error() -> None:
    rng = np.random.default_rng(13)
    params = UAVParams(
        actual_drag=np.array([0.19, 0.24, 0.21]),
        control_effectiveness=np.array([1.02, 0.91, 0.96]),
        wind_acceleration=np.array([-0.05, 0.07, -0.02]),
    )
    bounds = RobustSampledDataBounds()
    alpha = 2.0
    integration_step = bounds.sample_period / 100.0
    for _ in range(50):
        measured_velocity = rng.uniform(-1.0, 1.0, size=3)
        previous_action = rng.uniform(-1.0, 1.0, size=3)
        lower, upper = rate_limited_action_bounds(
            previous_action[None, :], (params,), bounds.sample_period
        )
        action = rng.uniform(lower, upper).reshape(3)
        velocity_error = rng.uniform(
            -bounds.velocity_error_inf, bounds.velocity_error_inf, size=3
        )
        process = rng.uniform(
            -bounds.process_acceleration_inf,
            bounds.process_acceleration_inf,
            size=3,
        )
        true_velocity = measured_velocity - velocity_error
        margin = velocity_sampled_data_margin(
            params,
            measured_velocity,
            previous_action,
            bounds,
            alpha=alpha,
        )
        component_limit = bounds.velocity_norm_bound / np.sqrt(3.0)
        measured_upper = (
            params.actual_drag * measured_velocity
            - params.wind_acceleration
            - params.control_effectiveness * action
            + alpha * (component_limit - measured_velocity)
        )
        measured_lower = (
            -params.actual_drag * measured_velocity
            + params.wind_acceleration
            + params.control_effectiveness * action
            + alpha * (component_limit + measured_velocity)
        )
        for _ in range(101):
            acceleration = _nominal_acceleration(params, true_velocity, action) + process
            true_upper = -acceleration + alpha * (component_limit - true_velocity)
            true_lower = acceleration + alpha * (component_limit + true_velocity)
            assert np.all(true_upper >= measured_upper - margin - 1e-10)
            assert np.all(true_lower >= measured_lower - margin - 1e-10)
            true_velocity = true_velocity + integration_step * acceleration


def test_robust_sampled_data_filter_tightens_rows_and_runs_safely() -> None:
    scenario = two_uav_crossing_scenario()
    short = simulate_multi_uav(scenario, duration=0.1, safety_enabled=True)
    states = short.control_states[0]
    previous = np.zeros((2, 3))
    ordinary = CentralizedHOCBFFilter(
        short.params, short.learning, scenario
    )
    robust = CentralizedHOCBFFilter(
        short.params,
        short.learning,
        scenario,
        robust_sampled_data_bounds=RobustSampledDataBounds(),
    )
    _, ordinary_lower, _, _ = ordinary.constraints(states, previous)
    robust_matrix, robust_lower, _, _ = robust.constraints(states, previous)
    assert np.all(robust_lower[: ordinary_lower.size] > ordinary_lower)
    assert robust_matrix.shape[0] == ordinary_lower.size + 12

    result = simulate_multi_uav(
        scenario,
        duration=2.0,
        safety_enabled=True,
        noise=MultiUAVNoise(0.005, 0.01, 0.03),
        noise_seed=17000,
        robust_sampled_data_bounds=RobustSampledDataBounds(),
    )
    assert not np.any(result.safety_fallback)
    assert np.min(result.pairwise_barriers) >= 0.0
    finite_margins = result.pointwise_feasibility_margin[
        np.isfinite(result.pointwise_feasibility_margin)
    ]
    assert finite_margins.size == result.actions_applied.shape[0]
    assert np.min(finite_margins) >= -result.learning.qp_feasibility_tolerance
    component_limit = RobustSampledDataBounds().velocity_norm_bound / np.sqrt(3.0)
    assert np.max(np.abs(result.states[:, :, 3:])) <= component_limit + 1e-9


def test_robust_simulation_rejects_out_of_certificate_inputs() -> None:
    scenario = two_uav_crossing_scenario()
    with pytest.raises(ValueError, match="uncertainty exceeds"):
        simulate_multi_uav(
            scenario,
            duration=0.1,
            noise=MultiUAVNoise(0.006, 0.01, 0.03),
            robust_sampled_data_bounds=RobustSampledDataBounds(),
        )

    scenario.initial_velocities[0, 0] = 3.0
    with pytest.raises(ValueError, match="velocity is outside"):
        simulate_multi_uav(
            scenario,
            duration=0.1,
            robust_sampled_data_bounds=RobustSampledDataBounds(),
        )
