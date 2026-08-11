from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from ma_isrl import (
    FiniteHorizonBackupExecutor,
    IncrementalCoordinatedHandoffBuilder,
    LearningParams,
    MeasurementConditionedTubeReset,
    MultiUAVNoise,
    RobustSampledDataBounds,
    analyze_multi_uav,
    audit_hybrid_backup_plan,
    build_aligned_backup_handoff,
    build_aligned_coordinated_handoff,
    build_coordinated_backup_plan,
    build_finite_horizon_backup_plan,
    build_measurement_conditioned_tube_reset,
    build_measurement_conditioned_suffix_tube_reset,
    build_nominal_admission_plan,
    certify_hover_terminal_set,
    hover_terminal_backup_action,
    hover_terminal_membership,
    coordinated_route_cohorts,
    four_uav_intersection_scenario,
    four_uav_obstacle_scenario,
    randomized_four_uav_obstacle_case,
    randomized_radial_uav_case,
    randomized_two_uav_obstacle_case,
    randomized_two_uav_terminal_admissible_obstacle_case,
    simulate_multi_uav,
    successor_prediction_error_bounds,
    terminal_admissible_four_uav_dense_start_case,
    terminal_admissible_two_uav_obstacle_case,
    two_uav_bottleneck_scenario,
    two_uav_crossing_scenario,
)
from ma_isrl.single_uav import UAVParams, rk4_step
from ma_isrl.multi_uav import _default_multi_params
from ma_isrl.wp2_terminal import (
    _exact_axis_coefficients,
    _rk4_axis_coefficients,
)


def test_successor_prediction_bound_contains_randomized_true_step() -> None:
    rng = np.random.default_rng(52000)
    bounds = RobustSampledDataBounds(
        position_error_inf=0.005,
        velocity_error_inf=0.01,
        process_acceleration_inf=0.03,
        sample_period=0.02,
        velocity_norm_bound=5.0,
    )
    prediction = successor_prediction_error_bounds(bounds)
    params = UAVParams()
    for _ in range(300):
        measured = rng.uniform(-1.0, 1.0, size=6)
        measured[3:] *= 2.0
        action = rng.uniform(-params.acceleration_limit, params.acceleration_limit)
        measurement_error = np.concatenate(
            [
                rng.uniform(
                    -bounds.position_error_inf,
                    bounds.position_error_inf,
                    size=3,
                ),
                rng.uniform(
                    -bounds.velocity_error_inf,
                    bounds.velocity_error_inf,
                    size=3,
                ),
            ]
        )
        process = rng.uniform(
            -bounds.process_acceleration_inf,
            bounds.process_acceleration_inf,
            size=3,
        )
        true_state = measured - measurement_error
        disturbed_params = UAVParams(
            nominal_drag=params.nominal_drag,
            actual_drag=params.actual_drag,
            control_effectiveness=params.control_effectiveness,
            wind_acceleration=params.wind_acceleration + process,
            acceleration_limit=params.acceleration_limit,
            acceleration_rate_limit=params.acceleration_rate_limit,
            speed_limit=params.speed_limit,
        )
        center = rk4_step(measured, action, bounds.sample_period, params)
        true_successor = rk4_step(
            true_state, action, bounds.sample_period, disturbed_params
        )
        error = np.abs(true_successor - center)
        assert np.max(error[:3]) <= prediction.position_error_inf + 1e-12
        assert np.max(error[3:]) <= prediction.velocity_error_inf + 1e-12


def test_successor_filter_has_positive_one_step_certificate() -> None:
    bounds = RobustSampledDataBounds()
    result = simulate_multi_uav(
        two_uav_crossing_scenario(),
        duration=0.2,
        noise=MultiUAVNoise(0.005, 0.01, 0.03),
        noise_seed=52001,
        robust_sampled_data_bounds=bounds,
        successor_feasibility_enabled=True,
    )
    metrics = analyze_multi_uav(result)
    assert metrics["safety_fallback_fraction"] == 0.0
    assert metrics["certified_backup_fraction"] == 0.0
    assert metrics["minimum_successor_feasibility_margin"] >= 0.0
    assert metrics["maximum_action_slew_ratio"] <= 1.0 + 1e-12


def test_successor_redesign_refuses_retired_reserve() -> None:
    with pytest.raises(ValueError, match="retired reserve"):
        simulate_multi_uav(
            two_uav_crossing_scenario(),
            duration=0.02,
            robust_sampled_data_bounds=RobustSampledDataBounds(),
            successor_feasibility_enabled=True,
            feasibility_reserve_fraction=0.1,
        )


def _sample_ellipsoid(
    rng: np.random.Generator, matrix: np.ndarray, radius: float
) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    direction = rng.normal(size=2)
    direction /= np.linalg.norm(direction)
    scale = rng.uniform(0.0, 1.0) ** 0.5
    inverse_square_root = (
        eigenvectors @ np.diag(1.0 / np.sqrt(eigenvalues)) @ eigenvectors.T
    )
    return radius * scale * (inverse_square_root @ direction)


def test_hover_terminal_set_is_robustly_invariant_in_randomized_steps() -> None:
    rng = np.random.default_rng(52002)
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    certificate = certify_hover_terminal_set(scenario, params, bounds)
    assert certificate.admitted
    for _ in range(200):
        states = np.zeros((scenario.agent_count, 6))
        states[:, :3] = certificate.anchors
        for agent, agent_certificate in enumerate(certificate.agents):
            for axis, axis_certificate in enumerate(agent_certificate.axes):
                sample = _sample_ellipsoid(
                    rng,
                    axis_certificate.lyapunov_matrix,
                    axis_certificate.ellipsoid_radius,
                )
                states[agent, axis] += sample[0]
                states[agent, 3 + axis] = sample[1]
        measurement = np.zeros_like(states)
        measurement[:, :3] = rng.uniform(
            -bounds.position_error_inf,
            bounds.position_error_inf,
            size=(scenario.agent_count, 3),
        )
        measurement[:, 3:] = rng.uniform(
            -bounds.velocity_error_inf,
            bounds.velocity_error_inf,
            size=(scenario.agent_count, 3),
        )
        action = hover_terminal_backup_action(
            states + measurement, certificate, params
        )
        process = rng.uniform(
            -bounds.process_acceleration_inf,
            bounds.process_acceleration_inf,
            size=(scenario.agent_count, 3),
        )
        successors = np.zeros_like(states)
        for agent, item in enumerate(params):
            disturbed = UAVParams(
                nominal_drag=item.nominal_drag,
                actual_drag=item.actual_drag,
                control_effectiveness=item.control_effectiveness,
                wind_acceleration=item.wind_acceleration + process[agent],
                acceleration_limit=item.acceleration_limit,
                acceleration_rate_limit=item.acceleration_rate_limit,
                speed_limit=item.speed_limit,
            )
            successors[agent] = rk4_step(
                states[agent], action[agent], bounds.sample_period, disturbed
            )
        next_measurement = np.zeros_like(states)
        next_measurement[:, :3] = rng.uniform(
            -bounds.position_error_inf,
            bounds.position_error_inf,
            size=(scenario.agent_count, 3),
        )
        next_measurement[:, 3:] = rng.uniform(
            -bounds.velocity_error_inf,
            bounds.velocity_error_inf,
            size=(scenario.agent_count, 3),
        )
        next_action = hover_terminal_backup_action(
            successors + next_measurement, certificate, params
        )
        for agent, agent_certificate in enumerate(certificate.agents):
            assert np.all(np.abs(action[agent]) <= params[agent].acceleration_limit)
            assert np.all(
                np.abs(next_action[agent] - action[agent])
                <= params[agent].acceleration_rate_limit * bounds.sample_period
                + 1e-12
            )
            for axis, axis_certificate in enumerate(agent_certificate.axes):
                value = np.array(
                    [
                        successors[agent, axis]
                        - certificate.anchors[agent, axis],
                        successors[agent, 3 + axis],
                    ]
                )
                assert (
                    value @ axis_certificate.lyapunov_matrix @ value
                    <= axis_certificate.ellipsoid_radius**2 + 1e-10
                )


def test_hover_terminal_membership_checks_first_slew_transition() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    certificate = certify_hover_terminal_set(scenario, params, bounds)
    states = np.concatenate(
        [certificate.anchors, np.zeros((scenario.agent_count, 3))], axis=1
    )
    equilibrium = np.vstack(
        [item.equilibrium_action for item in certificate.agents]
    )
    assert hover_terminal_membership(
        states, equilibrium, states, certificate, params, bounds
    )
    assert not hover_terminal_membership(
        states,
        equilibrium + 2.0,
        states,
        certificate,
        params,
        bounds,
    )


def test_hover_terminal_set_rejects_overlapping_anchor_tubes() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    anchors = np.array([[0.0, 0.0, 1.5], [0.8, 0.0, 1.5]])
    certificate = certify_hover_terminal_set(
        scenario, params, RobustSampledDataBounds(), anchors=anchors
    )
    assert not certificate.admitted
    assert any("overlap" in reason for reason in certificate.reasons)


def test_terminal_backup_mode_activates_and_holds_goals() -> None:
    result = simulate_multi_uav(
        two_uav_crossing_scenario(),
        duration=20.0,
        noise=MultiUAVNoise(0.005, 0.01, 0.03),
        noise_seed=52003,
        robust_sampled_data_bounds=RobustSampledDataBounds(),
        successor_feasibility_enabled=True,
        terminal_hover_backup_enabled=True,
    )
    metrics = analyze_multi_uav(result)
    assert metrics["terminal_backup_fraction"] > 0.0
    assert metrics["all_goals_reached_5cm"] == 1.0
    assert metrics["safety_fallback_fraction"] == 0.0
    assert metrics["maximum_action_slew_ratio"] <= 1.0 + 1e-12


def test_finite_horizon_backup_plan_is_safe_when_shifted_under_disturbance() -> None:
    rng = np.random.default_rng(52004)
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    center = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    center[0, 3] = 1.2
    center[1, 4] = 1.2
    initial_previous = np.zeros((scenario.agent_count, 3))
    plan = build_finite_horizon_backup_plan(
        center,
        initial_previous,
        scenario,
        params,
        bounds,
        maximum_steps=150,
    )
    assert plan.valid
    assert plan.horizon_steps > 2
    assert plan.terminal_certificate is not None
    for _ in range(30):
        executor = FiniteHorizonBackupExecutor(plan, params, bounds)
        initial_error = np.zeros_like(center)
        initial_error[:, :3] = rng.uniform(
            -bounds.position_error_inf,
            bounds.position_error_inf,
            size=(scenario.agent_count, 3),
        )
        initial_error[:, 3:] = rng.uniform(
            -bounds.velocity_error_inf,
            bounds.velocity_error_inf,
            size=(scenario.agent_count, 3),
        )
        true_state = center - initial_error
        measured_state = center.copy()
        previous_action = initial_previous.copy()
        for step in range(plan.horizon_steps):
            assert executor.phase == "transit"
            assert executor.remaining_transit_steps == plan.horizon_steps - step
            action = executor.command(measured_state, previous_action)
            for agent, item in enumerate(params):
                assert np.all(
                    np.abs(action[agent]) <= item.acceleration_limit + 1e-10
                )
                assert np.all(
                    np.abs(action[agent] - previous_action[agent])
                    <= item.acceleration_rate_limit * bounds.sample_period
                    + 1e-10
                )
            assert scenario.minimum_separation_h(true_state[:, :3]) >= 0.0
            process = rng.uniform(
                -bounds.process_acceleration_inf,
                bounds.process_acceleration_inf,
                size=(scenario.agent_count, 3),
            )
            successor = np.zeros_like(true_state)
            for agent, item in enumerate(params):
                disturbed = UAVParams(
                    nominal_drag=item.nominal_drag,
                    actual_drag=item.actual_drag,
                    control_effectiveness=item.control_effectiveness,
                    wind_acceleration=item.wind_acceleration + process[agent],
                    acceleration_limit=item.acceleration_limit,
                    acceleration_rate_limit=item.acceleration_rate_limit,
                    speed_limit=item.speed_limit,
                )
                successor[agent] = rk4_step(
                    true_state[agent], action[agent], bounds.sample_period, disturbed
                )
            measurement_error = np.zeros_like(true_state)
            measurement_error[:, :3] = rng.uniform(
                -bounds.position_error_inf,
                bounds.position_error_inf,
                size=(scenario.agent_count, 3),
            )
            measurement_error[:, 3:] = rng.uniform(
                -bounds.velocity_error_inf,
                bounds.velocity_error_inf,
                size=(scenario.agent_count, 3),
            )
            true_state = successor
            measured_state = true_state + measurement_error
            previous_action = action
            executor.shift()
        assert executor.phase == "terminal"
        terminal_action = executor.command(measured_state, previous_action)
        assert terminal_action.shape == previous_action.shape
        assert hover_terminal_membership(
            true_state,
            previous_action,
            measured_state,
            plan.terminal_certificate,
            params,
            bounds,
        )


def test_finite_horizon_backup_plan_rejects_unstoppable_close_encounter() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    states = np.array(
        [
            [-0.40, 0.0, 1.5, 1.5, 0.0, 0.0],
            [0.40, 0.0, 1.5, -1.5, 0.0, 0.0],
        ]
    )
    plan = build_finite_horizon_backup_plan(
        states,
        np.zeros((2, 3)),
        scenario,
        params,
        RobustSampledDataBounds(),
        maximum_steps=150,
    )
    assert not plan.valid
    assert "pairwise clearance" in plan.reason


def test_backup_executor_rejects_state_outside_certified_tube() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    states = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    plan = build_finite_horizon_backup_plan(
        states,
        np.zeros((scenario.agent_count, 3)),
        scenario,
        params,
        bounds,
        maximum_steps=150,
    )
    assert plan.valid
    executor = FiniteHorizonBackupExecutor(plan, params, bounds)
    displaced = states.copy()
    displaced[0, 0] += 0.5
    with pytest.raises(RuntimeError, match="outside the certified backup tube"):
        executor.command(displaced, np.zeros((scenario.agent_count, 3)))


def test_aligned_backup_handoff_preserves_policy_and_reaches_terminal() -> None:
    rng = np.random.default_rng(52005)
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    measured = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    measured[0, 3] = 1.2
    measured[1, 4] = 1.2
    previous = np.zeros((scenario.agent_count, 3))
    source = build_finite_horizon_backup_plan(
        measured, previous, scenario, params, bounds, maximum_steps=150
    )
    handoff_step = 20
    handoff = build_aligned_backup_handoff(
        source,
        handoff_step,
        scenario,
        params,
        bounds,
        maximum_steps=150,
    )
    assert handoff.valid
    executor = FiniteHorizonBackupExecutor(source, params, bounds)
    true_state = measured.copy()
    global_step = 0
    while executor.phase == "transit":
        if global_step == handoff_step:
            old_command = executor.command(measured, previous)
            replacement_command = handoff.replacement_plan.action(0, measured)
            assert np.allclose(old_command, replacement_command, atol=1e-12)
            assert executor.try_install_handoff(handoff)
            assert executor.step_index == 0
        action = executor.command(measured, previous)
        for agent, item in enumerate(params):
            assert np.all(np.abs(action[agent]) <= item.acceleration_limit + 1e-10)
            assert np.all(
                np.abs(action[agent] - previous[agent])
                <= item.acceleration_rate_limit * bounds.sample_period + 1e-10
            )
        process = rng.uniform(
            -bounds.process_acceleration_inf,
            bounds.process_acceleration_inf,
            size=(scenario.agent_count, 3),
        )
        successor = np.zeros_like(true_state)
        for agent, item in enumerate(params):
            disturbed = UAVParams(
                nominal_drag=item.nominal_drag,
                actual_drag=item.actual_drag,
                control_effectiveness=item.control_effectiveness,
                wind_acceleration=item.wind_acceleration + process[agent],
                acceleration_limit=item.acceleration_limit,
                acceleration_rate_limit=item.acceleration_rate_limit,
                speed_limit=item.speed_limit,
            )
            successor[agent] = rk4_step(
                true_state[agent], action[agent], bounds.sample_period, disturbed
            )
        error = np.zeros_like(successor)
        error[:, :3] = rng.uniform(
            -bounds.position_error_inf,
            bounds.position_error_inf,
            size=(scenario.agent_count, 3),
        )
        error[:, 3:] = rng.uniform(
            -bounds.velocity_error_inf,
            bounds.velocity_error_inf,
            size=(scenario.agent_count, 3),
        )
        true_state = successor
        measured = true_state + error
        previous = action
        executor.shift()
        global_step += 1
        assert scenario.minimum_separation_h(true_state[:, :3]) >= 0.0
    assert executor.phase == "terminal"
    executor.command(measured, previous)


def test_late_aligned_handoff_is_rejected_without_replacing_source() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    states = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    states[0, 3] = 1.2
    states[1, 4] = 1.2
    source = build_finite_horizon_backup_plan(
        states,
        np.zeros((scenario.agent_count, 3)),
        scenario,
        params,
        bounds,
        maximum_steps=150,
    )
    handoff = build_aligned_backup_handoff(
        source, 2, scenario, params, bounds, maximum_steps=150
    )
    assert handoff.valid
    executor = FiniteHorizonBackupExecutor(source, params, bounds)
    executor.shift()
    executor.shift()
    executor.shift()
    assert not executor.try_install_handoff(handoff)
    assert executor.plan is source
    assert executor.step_index == 3


def test_aligned_coordinated_handoff_preserves_source_policy() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    measured = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    measured[0, 3] = 1.2
    measured[1, 4] = 1.2
    source = build_finite_horizon_backup_plan(
        measured,
        np.zeros((scenario.agent_count, 3)),
        scenario,
        params,
        bounds,
        maximum_steps=300,
    )
    handoff = build_aligned_coordinated_handoff(
        source,
        20,
        scenario.goal_positions,
        np.array([True, False]),
        scenario,
        params,
        bounds,
        mission_prefix_steps=10,
    )

    assert handoff.valid, handoff.replacement_plan.reason
    assert np.allclose(
        handoff.replacement_plan.center_states[0], source.center_states[20], atol=1e-12
    )
    assert np.allclose(
        handoff.replacement_plan.tube_p_radii[0], source.tube_p_radii[20], atol=1e-12
    )
    assert np.allclose(
        handoff.replacement_plan.nominal_actions[0],
        source.nominal_actions[20],
        atol=1e-12,
    )
    assert handoff.replacement_plan.mission_prefix_steps == 10


def test_incremental_coordinated_builder_is_bounded_and_installable() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    measured = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    measured[0, 3] = 1.2
    measured[1, 4] = 1.2
    source = build_finite_horizon_backup_plan(
        measured,
        np.zeros((scenario.agent_count, 3)),
        scenario,
        params,
        bounds,
        maximum_steps=300,
    )
    active = np.array([True, False])
    builder = IncrementalCoordinatedHandoffBuilder(
        source,
        20,
        scenario.goal_positions,
        active,
        7,
        scenario,
        params,
        bounds,
        mission_prefix_steps=10,
        expansion_quota=16,
    )

    prior_total = 0
    for _ in range(30):
        result = builder.advance()
        assert 0 <= builder.last_advance_expansions <= 16
        assert builder.total_expansions >= prior_total
        prior_total = builder.total_expansions
        if result is not None:
            break
    assert builder.complete
    assert builder.valid, builder.reason
    assert builder.advance_calls > 1
    assert builder.total_expansions == builder.handoff.replacement_plan.horizon_steps

    executor = FiniteHorizonBackupExecutor(source, params, bounds)
    for _ in range(20):
        executor.shift()
    assert not builder.try_install(
        executor, scenario.goal_positions, active, target_generation=8
    )
    assert executor.plan is source
    assert builder.try_install(
        executor, scenario.goal_positions, active, target_generation=7
    )
    assert executor.plan is builder.handoff.replacement_plan
    assert executor.step_index == 0


def test_incremental_coordinated_builder_rejects_late_result() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    measured = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    measured[0, 3] = 1.2
    measured[1, 4] = 1.2
    source = build_finite_horizon_backup_plan(
        measured,
        np.zeros((scenario.agent_count, 3)),
        scenario,
        params,
        bounds,
    )
    active = np.array([True, False])
    builder = IncrementalCoordinatedHandoffBuilder(
        source,
        20,
        scenario.goal_positions,
        active,
        3,
        scenario,
        params,
        bounds,
        mission_prefix_steps=10,
    )
    while not builder.complete:
        builder.advance()
    assert builder.valid

    executor = FiniteHorizonBackupExecutor(source, params, bounds)
    for _ in range(21):
        executor.shift()
    assert not builder.try_install(
        executor, scenario.goal_positions, active, target_generation=3
    )
    assert executor.plan is source
    assert executor.step_index == 21


def test_measurement_conditioned_reset_preserves_command_and_tube() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    states = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    states[0, 3] = 1.2
    states[1, 4] = 1.2
    source = build_finite_horizon_backup_plan(
        states,
        np.zeros((scenario.agent_count, 3)),
        scenario,
        params,
        bounds,
    )
    step = 20
    measured = source.center_states[step].copy()
    previous = source.nominal_actions[step - 1].copy()
    reset = build_measurement_conditioned_tube_reset(
        source,
        step,
        measured,
        previous,
        scenario,
        params,
        bounds,
    )

    assert isinstance(reset, MeasurementConditionedTubeReset)
    assert reset.valid, reset.replacement_plan.reason
    assert np.allclose(
        reset.replacement_plan.action(0, measured),
        source.action(step, measured),
        rtol=0.0,
        atol=1e-12,
    )
    assert np.allclose(
        reset.replacement_plan.center_states[0], measured, atol=1e-12
    )
    assert np.allclose(
        reset.replacement_plan.tube_p_radii[0],
        reset.measurement_initial_p_radii,
        atol=1e-12,
    )
    assert np.all(
        reset.measurement_initial_p_radii
        <= source.tube_p_radii[step] + 1e-12
    )

    error_corners = np.array(
        [
            [-bounds.position_error_inf, -bounds.velocity_error_inf],
            [-bounds.position_error_inf, bounds.velocity_error_inf],
            [bounds.position_error_inf, -bounds.velocity_error_inf],
            [bounds.position_error_inf, bounds.velocity_error_inf],
        ]
    )
    certificate = reset.replacement_plan.terminal_certificate
    assert certificate is not None
    for agent, agent_certificate in enumerate(certificate.agents):
        for axis, axis_certificate in enumerate(agent_certificate.axes):
            corner_radii = np.sqrt(
                np.einsum(
                    "bi,ij,bj->b",
                    error_corners,
                    axis_certificate.lyapunov_matrix,
                    error_corners,
                )
            )
            assert np.max(corner_radii) <= (
                reset.measurement_initial_p_radii[agent, axis] + 1e-12
            )

    contract = audit_hybrid_backup_plan(
        reset.replacement_plan,
        measured,
        previous,
        scenario,
        params,
        bounds,
        expected_first_command=reset.source_command,
    )
    assert contract.admitted, contract.reasons


def test_measurement_conditioned_reset_installation_is_atomic() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    states = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    states[0, 3] = 1.2
    states[1, 4] = 1.2
    source = build_finite_horizon_backup_plan(
        states,
        np.zeros((scenario.agent_count, 3)),
        scenario,
        params,
        bounds,
    )
    step = 20
    measured = source.center_states[step].copy()
    previous = source.nominal_actions[step - 1].copy()
    reset = build_measurement_conditioned_tube_reset(
        source,
        step,
        measured,
        previous,
        scenario,
        params,
        bounds,
    )
    executor = FiniteHorizonBackupExecutor(source, params, bounds)
    for _ in range(step):
        executor.shift()

    changed_measurement = measured.copy()
    changed_measurement[0, 0] += 1e-6
    assert not executor.try_install_measurement_reset(
        reset, changed_measurement, previous
    )
    assert executor.plan is source
    changed_previous = previous.copy()
    changed_previous[0, 0] += 1e-6
    assert not executor.try_install_measurement_reset(
        reset, measured, changed_previous
    )
    assert executor.plan is source
    assert executor.try_install_measurement_reset(reset, measured, previous)
    assert executor.plan is reset.replacement_plan
    assert executor.step_index == 0


def test_measurement_conditioned_suffix_reset_shrinks_monotonically() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    states = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    states[0, 3] = 1.2
    states[1, 4] = 1.2
    source = build_finite_horizon_backup_plan(
        states,
        np.zeros((scenario.agent_count, 3)),
        scenario,
        params,
        bounds,
    )
    step = 20
    measured = source.center_states[step].copy()
    previous = source.nominal_actions[step - 1].copy()
    reset = build_measurement_conditioned_suffix_tube_reset(
        source,
        step,
        measured,
        previous,
        scenario,
        params,
        bounds,
    )

    assert reset.valid
    assert not reset.measurement_centered
    assert np.array_equal(
        reset.replacement_plan.center_states,
        source.center_states[step:],
    )
    assert np.array_equal(
        reset.replacement_plan.nominal_actions,
        source.nominal_actions[step:],
    )
    assert np.all(
        reset.replacement_plan.tube_p_radii
        <= source.tube_p_radii[step:] + 1e-12
    )
    assert np.allclose(
        reset.replacement_plan.action(0, measured),
        source.action(step, measured),
        rtol=0.0,
        atol=1e-12,
    )
    contract = audit_hybrid_backup_plan(
        reset.replacement_plan,
        measured,
        previous,
        scenario,
        params,
        bounds,
        expected_first_command=reset.source_command,
    )
    assert contract.admitted, contract.reasons


def test_nominal_admission_plan_reproduces_command_and_center_dynamics() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    measured = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    candidate = np.array([[0.12, 0.0, 0.0], [0.0, 0.12, 0.0]])
    plan = build_nominal_admission_plan(
        measured,
        np.zeros((scenario.agent_count, 3)),
        candidate,
        scenario,
        params,
        bounds,
        separation_gain=0.0,
    )
    assert plan.valid
    assert np.allclose(plan.action(0, measured), candidate, atol=1e-12)
    for step in range(plan.horizon_steps):
        expected = np.vstack(
            [
                rk4_step(
                    plan.center_states[step, agent],
                    plan.nominal_actions[step, agent],
                    bounds.sample_period,
                    params[agent],
                )
                for agent in range(scenario.agent_count)
            ]
        )
        assert np.allclose(
            plan.center_states[step + 1], expected, atol=1e-12
        )


def test_complete_mission_admission_retains_a_certified_backup() -> None:
    result = simulate_multi_uav(
        two_uav_crossing_scenario(),
        duration=5.0,
        noise=MultiUAVNoise(0.005, 0.01, 0.03),
        noise_seed=52040,
        robust_sampled_data_bounds=RobustSampledDataBounds(),
        successor_feasibility_enabled=True,
        terminal_hover_backup_enabled=True,
        finite_horizon_backup_enabled=True,
    )
    metrics = analyze_multi_uav(result)
    assert metrics["backup_plan_availability_fraction"] == 1.0
    assert metrics["mission_action_admission_fraction"] > 0.5
    assert metrics["backup_plan_shift_fraction"] > 0.0
    assert metrics["pairwise_violation_fraction"] == 0.0
    assert metrics["safety_fallback_fraction"] == 0.0
    assert metrics["safety_deadline_miss_fraction"] == 0.0
    assert metrics["maximum_action_slew_ratio"] <= 1.0 + 1e-12


def test_coordinated_route_cohorts_serialize_crossing_and_pair_swaps() -> None:
    assert coordinated_route_cohorts(two_uav_crossing_scenario()) == ((0,), (1,))
    assert coordinated_route_cohorts(four_uav_intersection_scenario()) == (
        (0, 2),
        (1, 3),
    )


def test_bottleneck_route_stages_clear_of_the_parked_first_agent() -> None:
    scenario = two_uav_bottleneck_scenario()
    parked = scenario.goal_positions[0]
    second_route = scenario.waypoints[1]

    assert len(second_route) == 3
    assert np.allclose(second_route[0][1], scenario.initial_positions[1, 1])
    assert np.linalg.norm(second_route[1] - parked) > scenario.minimum_separation


@pytest.mark.parametrize(
    "scenario_factory",
    [four_uav_intersection_scenario, four_uav_obstacle_scenario],
)
def test_four_way_route_has_distinct_entry_and_exit_waypoints(
    scenario_factory,
) -> None:
    scenario = scenario_factory()
    center = (
        scenario.obstacles[0].center
        if scenario.obstacles
        else np.array([0.0, 0.0, 1.5])
    )

    assert all(len(route) == 2 for route in scenario.waypoints)
    for agent, route in enumerate(scenario.waypoints):
        direction = scenario.goal_positions[agent] - center
        direction /= np.linalg.norm(direction)
        assert np.dot(route[0] - center, direction) < 0.0
        assert np.dot(route[1] - center, direction) > 0.0


@pytest.mark.parametrize(
    "scenario_factory",
    [
        four_uav_obstacle_scenario,
        lambda: randomized_four_uav_obstacle_case(52061)[0],
    ],
)
def test_four_way_obstacle_waypoints_clear_vehicle_inflated_obstacle(
    scenario_factory,
) -> None:
    scenario = scenario_factory()
    obstacle = scenario.obstacles[0]
    inflated_radius = obstacle.radius + obstacle.margin + scenario.vehicle_radius

    clearances = [
        np.linalg.norm(waypoint - obstacle.center) - inflated_radius
        for route in scenario.waypoints
        for waypoint in route
    ]
    assert min(clearances) >= 0.25 - 1e-12


@pytest.mark.parametrize(
    "scenario_factory",
    [
        lambda: randomized_two_uav_obstacle_case(52062)[0],
        lambda: randomized_two_uav_terminal_admissible_obstacle_case(52063)[0],
    ],
)
def test_two_uav_obstacle_waypoints_clear_vehicle_inflated_obstacle(
    scenario_factory,
) -> None:
    scenario = scenario_factory()
    obstacle = scenario.obstacles[0]
    inflated_radius = obstacle.radius + obstacle.margin + scenario.vehicle_radius
    clearances = [
        np.linalg.norm(waypoint - obstacle.center) - inflated_radius
        for route in scenario.waypoints
        for waypoint in route
    ]
    assert min(clearances) >= 0.25 - 1e-12


@pytest.mark.parametrize("agent_count", [6, 8])
@pytest.mark.parametrize("with_obstacle", [False, True])
def test_radial_route_has_distinct_entry_and_exit_waypoints(
    agent_count: int,
    with_obstacle: bool,
) -> None:
    scenario, _ = randomized_radial_uav_case(
        52056 + agent_count + int(with_obstacle),
        agent_count,
        with_obstacle=with_obstacle,
    )
    center = np.mean(
        np.vstack([0.5 * (route[0] + route[1]) for route in scenario.waypoints]),
        axis=0,
    )

    assert all(len(route) == 3 for route in scenario.waypoints)
    assert coordinated_route_cohorts(scenario) == (tuple(range(agent_count)),)
    route_midpoints = np.vstack(
        [0.5 * (route[0] + route[1]) for route in scenario.waypoints]
    )
    adjacent_distance = np.linalg.norm(
        route_midpoints - np.roll(route_midpoints, 1, axis=0),
        axis=1,
    )
    assert np.min(adjacent_distance) >= 2.0 * scenario.minimum_separation - 1e-12
    for agent, route in enumerate(scenario.waypoints):
        direction = scenario.goal_positions[agent] - center
        direction /= np.linalg.norm(direction)
        assert np.dot(route[0] - center, direction) < 0.0
        assert np.dot(route[1] - center, direction) > 0.0
        assert np.dot(route[2] - center, direction) > np.dot(
            route[1] - center, direction
        )


def test_coordinated_plan_contains_reusable_route_and_stopping_suffix() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    measured = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    plan = build_coordinated_backup_plan(
        measured,
        np.zeros((scenario.agent_count, 3)),
        np.zeros((scenario.agent_count, 3)),
        scenario.goal_positions,
        np.array([True, False]),
        scenario,
        params,
        bounds,
        mission_prefix_steps=10,
    )

    assert plan.valid
    assert plan.mission_prefix_steps == 10
    assert plan.horizon_steps > plan.mission_prefix_steps
    assert plan.terminal_certificate is not None
    assert plan.minimum_pair_clearance >= 0.0
    assert plan.minimum_action_clearance >= 0.0
    assert plan.minimum_slew_clearance >= -1e-10


def test_rk4_remainder_certificate_covers_exact_zero_order_hold_flow() -> None:
    rng = np.random.default_rng(52059)
    params = UAVParams()
    bounds = RobustSampledDataBounds()
    certificate = certify_hover_terminal_set(
        two_uav_crossing_scenario(),
        _default_multi_params(2),
        bounds,
    )
    velocity_bound = bounds.velocity_norm_bound / np.sqrt(3.0)
    for axis, axis_certificate in enumerate(certificate.agents[0].axes):
        rk4_plant, rk4_input = _rk4_axis_coefficients(
            float(params.actual_drag[axis]), bounds.sample_period
        )
        exact_plant, exact_input = _exact_axis_coefficients(
            float(params.actual_drag[axis]), bounds.sample_period
        )
        constant_bound = (
            params.control_effectiveness[axis] * params.acceleration_limit[axis]
            + abs(params.wind_acceleration[axis])
        )
        for _ in range(200):
            velocity = rng.uniform(-velocity_bound, velocity_bound)
            constant = rng.uniform(-constant_bound, constant_bound)
            state = np.array([0.0, velocity])
            error = (
                (exact_plant - rk4_plant) @ state
                + (exact_input - rk4_input) * constant
            )
            p_radius = float(
                np.sqrt(
                    error
                    @ axis_certificate.lyapunov_matrix
                    @ error
                )
            )
            assert p_radius <= axis_certificate.discretization_radius + 1e-15
            feedback = np.array([-2.0, -2.0])
            assert (
                abs(float(feedback @ error))
                <= axis_certificate.discretization_slew_bound + 1e-15
            )


def test_hybrid_contract_audits_recentered_replacement_and_radius_recursion() -> None:
    scenario = two_uav_crossing_scenario()
    params = _default_multi_params(scenario.agent_count)
    bounds = RobustSampledDataBounds()
    measured = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    previous = np.zeros((scenario.agent_count, 3))
    retained_command = np.zeros((scenario.agent_count, 3))
    plan = build_coordinated_backup_plan(
        measured,
        previous,
        retained_command,
        scenario.goal_positions,
        np.array([True, False]),
        scenario,
        params,
        bounds,
        mission_prefix_steps=10,
    )
    contract = audit_hybrid_backup_plan(
        plan,
        measured,
        previous,
        scenario,
        params,
        bounds,
        expected_first_command=retained_command,
    )
    assert contract.admitted, contract.reasons
    assert contract.minimum_initial_measurement_margin >= -1e-12
    assert contract.minimum_radius_recurrence_margin >= -1e-12
    assert contract.terminal_containment_margin >= -1e-12
    assert contract.terminal_slew_margin >= -1e-12
    assert contract.replacement_command_mismatch == 0.0

    corrupted_radii = plan.tube_p_radii.copy()
    corrupted_radii[1] *= 0.5
    corrupted = replace(plan, tube_p_radii=corrupted_radii)
    rejected = audit_hybrid_backup_plan(
        corrupted,
        measured,
        previous,
        scenario,
        params,
        bounds,
        expected_first_command=retained_command,
    )
    assert not rejected.admitted
    assert any("successor recurrence" in reason for reason in rejected.reasons)


def test_coordinated_prefix_reuse_completes_serialized_crossing() -> None:
    result = simulate_multi_uav(
        two_uav_crossing_scenario(),
        duration=15.0,
        noise=MultiUAVNoise(0.005, 0.01, 0.03),
        noise_seed=52050,
        learning=LearningParams(qp_deadline_ms=100.0),
        robust_sampled_data_bounds=RobustSampledDataBounds(),
        successor_feasibility_enabled=True,
        terminal_hover_backup_enabled=True,
        coordinated_backup_enabled=True,
        coordinated_prefix_steps=25,
    )
    metrics = analyze_multi_uav(result)

    assert metrics["all_goals_reached_5cm"] == 1.0
    assert metrics["deadlock_detected"] == 0.0
    assert metrics["pairwise_violation_fraction"] == 0.0
    assert metrics["backup_plan_availability_fraction"] == 1.0
    assert metrics["coordinated_prefix_reuse_fraction"] > 0.5
    assert metrics["backup_plan_build_fraction"] < 0.25
    assert metrics["safety_fallback_fraction"] == 0.0
    assert metrics["safety_deadline_miss_fraction"] == 0.0
    assert metrics["maximum_action_slew_ratio"] <= 1.0 + 1e-12


def test_incremental_coordinated_planner_completes_serialized_crossing() -> None:
    result = simulate_multi_uav(
        two_uav_crossing_scenario(),
        duration=15.0,
        noise=MultiUAVNoise(0.005, 0.01, 0.03),
        noise_seed=52051,
        robust_sampled_data_bounds=RobustSampledDataBounds(),
        successor_feasibility_enabled=True,
        terminal_hover_backup_enabled=True,
        coordinated_backup_enabled=True,
        coordinated_prefix_steps=25,
        coordinated_incremental_planner_enabled=True,
        coordinated_planner_expansion_quota=16,
    )
    metrics = analyze_multi_uav(result)

    assert metrics["all_goals_reached_5cm"] == 1.0
    assert metrics["deadlock_detected"] == 0.0
    assert metrics["pairwise_violation_fraction"] == 0.0
    assert metrics["backup_plan_availability_fraction"] == 1.0
    assert metrics["coordinated_incremental_handoff_count"] > 0.0
    assert metrics["coordinated_incremental_expansion_max"] <= 16.0
    assert metrics["safety_fallback_fraction"] == 0.0
    assert metrics["safety_deadline_miss_fraction"] == 0.0
    assert metrics["maximum_action_slew_ratio"] <= 1.0 + 1e-12
    assert result.coordinated_planner_attempts
    assert any(
        attempt.outcome == "installed"
        for attempt in result.coordinated_planner_attempts
    )
    for attempt in result.coordinated_planner_attempts:
        assert attempt.started_sample <= attempt.completed_sample
        assert 0 <= attempt.source_step < attempt.source_horizon
        assert attempt.source_step <= attempt.handoff_step < attempt.source_horizon
        assert attempt.expansions >= 0
        assert attempt.active_agents
        assert len(attempt.waypoint_indices) == 2
        assert np.isfinite(attempt.maximum_source_tube_radius)
        assert np.isfinite(attempt.minimum_source_pair_center_clearance)
        assert np.isfinite(attempt.minimum_active_target_distance)


def test_measurement_suffix_reset_completes_fixed_obstacle_case() -> None:
    scenario, params = terminal_admissible_two_uav_obstacle_case()
    result = simulate_multi_uav(
        scenario,
        duration=35.0,
        params=params,
        noise=MultiUAVNoise(0.005, 0.01, 0.03),
        noise_seed=52052,
        robust_sampled_data_bounds=RobustSampledDataBounds(),
        successor_feasibility_enabled=True,
        terminal_hover_backup_enabled=True,
        coordinated_backup_enabled=True,
        coordinated_prefix_steps=25,
        coordinated_terminal_guidance_slack=0.02,
        coordinated_incremental_planner_enabled=True,
        coordinated_planner_expansion_quota=16,
        coordinated_handoff_lead_steps=25,
        coordinated_measurement_tube_reset_enabled=True,
    )
    metrics = analyze_multi_uav(result)

    assert metrics["all_goals_reached_5cm"] == 1.0
    assert metrics["all_waypoints_completed"] == 1.0
    assert metrics["deadlock_detected"] == 0.0
    assert metrics["pairwise_violation_fraction"] == 0.0
    assert metrics["obstacle_violation_fraction"] == 0.0
    assert metrics["backup_plan_availability_fraction"] == 1.0
    assert metrics["coordinated_measurement_tube_reset_count"] > 0.0
    assert metrics["coordinated_measurement_tube_reset_max_ms"] < 20.0
    assert metrics["coordinated_incremental_expansion_max"] <= 16.0
    assert metrics["safety_fallback_fraction"] == 0.0
    assert metrics["safety_deadline_miss_fraction"] == 0.0
    assert metrics["maximum_action_slew_ratio"] <= 1.0 + 1e-12
    assert result.coordinated_planner_attempts
    assert any(
        attempt.outcome == "suffix_reset_installed"
        for attempt in result.coordinated_planner_attempts
    )
    assert all(
        np.isfinite(attempt.minimum_source_obstacle_center_clearance)
        for attempt in result.coordinated_planner_attempts
    )


def test_two_waypoint_route_completes_fixed_four_uav_obstacle_case() -> None:
    result = simulate_multi_uav(
        four_uav_obstacle_scenario(),
        duration=50.0,
        noise=MultiUAVNoise(0.005, 0.01, 0.03),
        noise_seed=52053,
        robust_sampled_data_bounds=RobustSampledDataBounds(),
        successor_feasibility_enabled=True,
        terminal_hover_backup_enabled=True,
        coordinated_backup_enabled=True,
        coordinated_prefix_steps=25,
        coordinated_terminal_guidance_slack=0.02,
        coordinated_incremental_planner_enabled=True,
        coordinated_planner_expansion_quota=16,
        coordinated_handoff_lead_steps=25,
        coordinated_measurement_tube_reset_enabled=True,
    )
    metrics = analyze_multi_uav(result)

    assert metrics["all_goals_reached_5cm"] == 1.0
    assert metrics["all_waypoints_completed"] == 1.0
    assert metrics["deadlock_detected"] == 0.0
    assert metrics["pairwise_violation_fraction"] == 0.0
    assert metrics["obstacle_violation_fraction"] == 0.0
    assert metrics["backup_plan_availability_fraction"] == 1.0
    assert metrics["coordinated_incremental_expansion_max"] <= 16.0
    assert metrics["safety_fallback_fraction"] == 0.0
    assert metrics["safety_deadline_miss_fraction"] == 0.0
    assert metrics["maximum_action_slew_ratio"] <= 1.0 + 1e-12


def test_staged_route_completes_fixed_two_uav_bottleneck_case() -> None:
    result = simulate_multi_uav(
        two_uav_bottleneck_scenario(),
        duration=35.0,
        noise=MultiUAVNoise(0.005, 0.01, 0.03),
        noise_seed=52057,
        robust_sampled_data_bounds=RobustSampledDataBounds(),
        successor_feasibility_enabled=True,
        terminal_hover_backup_enabled=True,
        coordinated_backup_enabled=True,
        coordinated_prefix_steps=25,
        coordinated_terminal_guidance_slack=0.02,
        coordinated_incremental_planner_enabled=True,
        coordinated_planner_expansion_quota=16,
        coordinated_handoff_lead_steps=25,
        coordinated_measurement_tube_reset_enabled=True,
    )
    metrics = analyze_multi_uav(result)

    assert metrics["all_goals_reached_5cm"] == 1.0
    assert metrics["all_waypoints_completed"] == 1.0
    assert metrics["deadlock_detected"] == 0.0
    assert metrics["pairwise_violation_fraction"] == 0.0
    assert metrics["obstacle_violation_fraction"] == 0.0
    assert metrics["backup_plan_availability_fraction"] == 1.0
    assert metrics["coordinated_incremental_expansion_max"] <= 16.0
    assert metrics["safety_fallback_fraction"] == 0.0
    assert metrics["safety_deadline_miss_fraction"] == 0.0
    assert metrics["maximum_action_slew_ratio"] <= 1.0 + 1e-12


@pytest.mark.parametrize("case_name", ["intersection", "dense"])
def test_two_waypoint_route_completes_fixed_four_uav_nonobstacle_cases(
    case_name: str,
) -> None:
    if case_name == "intersection":
        scenario = four_uav_intersection_scenario()
        params = None
        noise_seed = 52054
    else:
        scenario, params = terminal_admissible_four_uav_dense_start_case()
        noise_seed = 52055
    result = simulate_multi_uav(
        scenario,
        duration=50.0,
        params=params,
        noise=MultiUAVNoise(0.005, 0.01, 0.03),
        noise_seed=noise_seed,
        robust_sampled_data_bounds=RobustSampledDataBounds(),
        successor_feasibility_enabled=True,
        terminal_hover_backup_enabled=True,
        coordinated_backup_enabled=True,
        coordinated_prefix_steps=25,
        coordinated_terminal_guidance_slack=0.02,
        coordinated_incremental_planner_enabled=True,
        coordinated_planner_expansion_quota=16,
        coordinated_handoff_lead_steps=25,
        coordinated_measurement_tube_reset_enabled=True,
    )
    metrics = analyze_multi_uav(result)

    assert metrics["all_goals_reached_5cm"] == 1.0
    assert metrics["all_waypoints_completed"] == 1.0
    assert metrics["deadlock_detected"] == 0.0
    assert metrics["pairwise_violation_fraction"] == 0.0
    assert metrics["backup_plan_availability_fraction"] == 1.0
    assert metrics["coordinated_incremental_expansion_max"] <= 16.0
    assert metrics["safety_fallback_fraction"] == 0.0
    assert metrics["safety_deadline_miss_fraction"] == 0.0
    assert metrics["maximum_action_slew_ratio"] <= 1.0 + 1e-12
