import numpy as np
import pytest

from ma_isrl import (
    CentralizedHOCBFFilter,
    CirculationEmbeddedHOCBFFilter,
    EqualResponsibilityHOCBFFilter,
    LearningParams,
    RobustSampledDataBounds,
    default_multi_uav_params,
    simulate_multi_uav,
    two_uav_crossing_scenario,
)
from ma_isrl.multi_uav import MultiUAVScenario, _circulation_reference_terms


def test_equal_responsibility_splits_each_pairwise_row_exactly() -> None:
    scenario = two_uav_crossing_scenario()
    params = default_multi_uav_params(2)
    learning = LearningParams()
    bounds = RobustSampledDataBounds(sample_period=learning.dt)
    centralized = CentralizedHOCBFFilter(
        params,
        learning,
        scenario,
        robust_sampled_data_bounds=bounds,
    )
    baseline = EqualResponsibilityHOCBFFilter(
        params,
        learning,
        scenario,
        robust_sampled_data_bounds=bounds,
    )
    states = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    previous = np.zeros((2, 3))
    central_matrix, central_lower, _, _ = centralized.constraints(states, previous)
    split_matrix, split_lower, _, _ = baseline.constraints(states, previous)

    assert split_matrix.shape[0] == central_matrix.shape[0] + 1
    np.testing.assert_allclose(split_matrix[0, :3], central_matrix[0, :3])
    np.testing.assert_allclose(split_matrix[0, 3:], 0.0)
    np.testing.assert_allclose(split_matrix[1, :3], 0.0)
    np.testing.assert_allclose(split_matrix[1, 3:], central_matrix[0, 3:])
    np.testing.assert_allclose(split_lower[:2], 0.5 * central_lower[0])
    np.testing.assert_allclose(split_matrix[2:], central_matrix[1:])
    np.testing.assert_allclose(split_lower[2:], central_lower[1:])


def test_equal_responsibility_rows_imply_centralized_pairwise_row() -> None:
    scenario = two_uav_crossing_scenario()
    params = default_multi_uav_params(2)
    learning = LearningParams()
    centralized = CentralizedHOCBFFilter(params, learning, scenario)
    baseline = EqualResponsibilityHOCBFFilter(params, learning, scenario)
    states = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    previous = np.zeros((2, 3))
    central_matrix, central_lower, _, _ = centralized.constraints(states, previous)
    split_matrix, split_lower, _, _ = baseline.constraints(states, previous)
    candidate = np.zeros(6)
    # Algebraic contract: summing the two split residuals reproduces the
    # centralized pair residual for every candidate action.
    split_residual = np.sum(split_matrix[:2] @ candidate - split_lower[:2])
    central_residual = float(central_matrix[0] @ candidate - central_lower[0])
    assert split_residual == pytest.approx(central_residual)


def test_simulator_accepts_equal_responsibility_baseline() -> None:
    result = simulate_multi_uav(
        two_uav_crossing_scenario(),
        duration=0.1,
        safety_enabled=True,
        safety_filter_kind="equal_responsibility",
    )
    assert result.states.shape[0] == 5


def test_equal_responsibility_cannot_masquerade_as_successor_filter() -> None:
    with pytest.raises(ValueError, match="only implemented for the centralized"):
        simulate_multi_uav(
            two_uav_crossing_scenario(),
            duration=0.1,
            safety_enabled=True,
            successor_feasibility_enabled=True,
            safety_filter_kind="equal_responsibility",
        )


def _close_head_on_scenario() -> MultiUAVScenario:
    return MultiUAVScenario(
        name="close_head_on",
        initial_positions=np.array([[-0.5, 0.0, 1.5], [0.5, 0.0, 1.5]]),
        initial_velocities=np.zeros((2, 3)),
        goal_positions=np.array([[1.5, 0.0, 1.5], [-1.5, 0.0, 1.5]]),
    )


def test_circulation_baseline_adds_one_horizontal_row_per_active_agent() -> None:
    scenario = _close_head_on_scenario()
    params = default_multi_uav_params(2)
    learning = LearningParams()
    baseline = CirculationEmbeddedHOCBFFilter(params, learning, scenario)
    states = np.concatenate(
        [scenario.initial_positions, scenario.initial_velocities], axis=1
    )
    previous = np.zeros((2, 3))
    nominal = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    baseline._circulation_nominal_actions = nominal
    baseline._circulation_previous_actions = previous
    equal = EqualResponsibilityHOCBFFilter(params, learning, scenario)
    equal_matrix, _, _, _ = equal.constraints(states, previous)
    matrix, _, _, _ = baseline.constraints(states, previous)
    assert matrix.shape[0] == equal_matrix.shape[0] + 2
    assert baseline._last_circulation_active_agents == 2
    np.testing.assert_allclose(matrix[-2:, [2, 5]], 0.0)


@pytest.mark.parametrize(
    ("clearance", "outward", "nominal", "expected_tangent", "expected_gain", "expected_threshold"),
    [
        (0.60, [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0, 0.0], 0.9975606785047452, 0.9863027696263593),
        (0.90, [0.0, -1.0], [0.6, 0.8], [1.0, 0.0, 0.0], -0.9974579674738373, -1.9961997255677648),
        (1.40, [1.0, 0.0], [-0.8, 0.6], [0.0, 1.0, 0.0], -0.9999998139646454, -1.9999997218818428),
    ],
)
def test_circulation_terms_match_released_reference_values(
    clearance,
    outward,
    nominal,
    expected_tangent,
    expected_gain,
    expected_threshold,
) -> None:
    tangent, gain, threshold = _circulation_reference_terms(
        clearance,
        np.asarray(outward),
        np.asarray(nominal),
        2.0,
    )
    np.testing.assert_allclose(tangent, expected_tangent, atol=1e-15)
    assert gain == pytest.approx(expected_gain, abs=1e-15)
    assert threshold == pytest.approx(expected_threshold, abs=1e-15)


def test_circulation_baseline_is_active_and_safe_in_short_simulation() -> None:
    result = simulate_multi_uav(
        _close_head_on_scenario(),
        duration=0.2,
        safety_enabled=True,
        safety_filter_kind="circulation_embedded",
    )
    metrics = __import__("ma_isrl").analyze_multi_uav(result)
    assert metrics["circulation_active_fraction"] > 0.0
    assert metrics["circulation_rejection_fraction"] >= 0.0
    assert metrics["pairwise_violation_fraction"] == 0.0


def test_circulation_latch_resets_when_active_waypoint_changes() -> None:
    scenario = _close_head_on_scenario()
    safety_filter = CirculationEmbeddedHOCBFFilter(
        default_multi_uav_params(2),
        LearningParams(),
        scenario,
    )
    safety_filter._circulation_holding[:] = True
    new_targets = scenario.goal_positions.copy()
    new_targets[0, 1] += 0.5
    safety_filter.set_navigation_targets(new_targets)
    assert not safety_filter.circulation_holding[0]
    assert safety_filter.circulation_holding[1]
