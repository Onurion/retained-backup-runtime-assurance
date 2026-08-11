"""Executable bounds for the WP2 robust sampled-data HOCBF theory gate.

The functions in this module do not silently turn the existing empirical
buffer into a theorem.  They expose a conservative sufficient margin for the
declared acceleration-command model and an exact pointwise LP certificate for
the rate-limited HOCBF input polytope.  Safety remains conditional on the stated
velocity envelope and on a feasible certified input at every sample.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog

from .single_uav import UAVParams


Array = NDArray[np.float64]


@dataclass(frozen=True)
class RobustSampledDataBounds:
    """Norm bounds used by the zero-order-hold robustness certificate."""

    position_error_inf: float = 0.005
    velocity_error_inf: float = 0.01
    process_acceleration_inf: float = 0.03
    sample_period: float = 0.02
    velocity_norm_bound: float = 5.0

    def __post_init__(self) -> None:
        nonnegative = (
            self.position_error_inf,
            self.velocity_error_inf,
            self.process_acceleration_inf,
        )
        if any(not np.isfinite(value) or value < 0.0 for value in nonnegative):
            raise ValueError("uncertainty bounds must be finite and non-negative")
        if (
            not np.isfinite(self.sample_period)
            or self.sample_period <= 0.0
            or not np.isfinite(self.velocity_norm_bound)
            or self.velocity_norm_bound <= 0.0
        ):
            raise ValueError("sample period and velocity envelope must be positive")


@dataclass(frozen=True)
class HOCBFMarginBreakdown:
    """Conservative components of one sampled-data HOCBF tightening."""

    measurement: float
    process: float
    intersample: float
    total: float
    relative_position_error_norm: float
    relative_velocity_error_norm: float
    relative_process_acceleration_norm: float
    interval_position_norm_bound: float
    interval_velocity_norm_bound: float
    nominal_relative_acceleration_norm_bound: float
    true_relative_acceleration_norm_bound: float


@dataclass(frozen=True)
class PointwiseFeasibilityCertificate:
    """Exact max-min slack certificate for linear HOCBF rows and a rate box."""

    feasible: bool
    maximum_minimum_residual: float
    witness_action: Array
    action_lower: Array
    action_upper: Array
    solver_message: str


@dataclass(frozen=True)
class SuccessorPredictionBounds:
    """Componentwise error radius for a one-step nominal state prediction.

    The prediction starts from the current measured state, propagates the
    declared zero-order-hold action with the nominal plant, and is compared
    with the unknown true successor.  Positive diagonal drag is dissipative,
    so dropping it gives a conservative componentwise bound.
    """

    position_error_inf: float
    velocity_error_inf: float


def successor_prediction_error_bounds(
    bounds: RobustSampledDataBounds,
) -> SuccessorPredictionBounds:
    """Bound true one-step state error around a measured-state prediction."""

    period = bounds.sample_period
    velocity_error = (
        bounds.velocity_error_inf
        + period * bounds.process_acceleration_inf
    )
    position_error = (
        bounds.position_error_inf
        + period * bounds.velocity_error_inf
        + 0.5 * period**2 * bounds.process_acceleration_inf
    )
    return SuccessorPredictionBounds(
        position_error_inf=float(position_error),
        velocity_error_inf=float(velocity_error),
    )


def successor_robust_bounds(
    bounds: RobustSampledDataBounds,
) -> RobustSampledDataBounds:
    """Bounds for certifying a stored action from a predicted successor center.

    These radii include current measurement error and process acceleration over
    the prediction step.  The returned process bound then covers the following
    hold interval in the ordinary sampled-data HOCBF tightening.
    """

    prediction = successor_prediction_error_bounds(bounds)
    return RobustSampledDataBounds(
        position_error_inf=prediction.position_error_inf,
        velocity_error_inf=prediction.velocity_error_inf,
        process_acceleration_inf=bounds.process_acceleration_inf,
        sample_period=bounds.sample_period,
        velocity_norm_bound=bounds.velocity_norm_bound,
    )


def _agent_nominal_acceleration_bound(
    params: UAVParams,
    velocity_norm_bound: float,
    previous_action: Array | None = None,
    sample_period: float | None = None,
) -> float:
    drift = float(np.max(params.actual_drag)) * velocity_norm_bound
    wind = float(np.linalg.norm(params.wind_acceleration))
    action_limit = params.acceleration_limit
    if previous_action is not None:
        previous_action = np.asarray(previous_action, dtype=float)
        if previous_action.shape != (3,) or not np.all(np.isfinite(previous_action)):
            raise ValueError("previous action must be finite with shape (3,)")
        if sample_period is None or sample_period <= 0.0:
            raise ValueError("sample period is required with a previous action")
        delta = params.acceleration_rate_limit * sample_period
        lower = np.maximum(-params.acceleration_limit, previous_action - delta)
        upper = np.minimum(params.acceleration_limit, previous_action + delta)
        action_limit = np.maximum(np.abs(lower), np.abs(upper))
    control = float(
        np.linalg.norm(params.control_effectiveness * action_limit)
    )
    return drift + wind + control


def _agent_true_acceleration_bound(
    params: UAVParams,
    bounds: RobustSampledDataBounds,
    previous_action: Array | None = None,
) -> float:
    return _agent_nominal_acceleration_bound(
        params,
        bounds.velocity_norm_bound,
        previous_action,
        bounds.sample_period,
    ) + np.sqrt(3.0) * bounds.process_acceleration_inf


def _local_agent_acceleration_bounds(
    params: UAVParams,
    measured_velocity: Array,
    bounds: RobustSampledDataBounds,
    previous_action: Array | None,
) -> tuple[float, float]:
    """Bound nominal sample and true interval acceleration from local velocity."""

    measured_velocity = np.asarray(measured_velocity, dtype=float)
    if measured_velocity.shape != (3,) or not np.all(np.isfinite(measured_velocity)):
        raise ValueError("measured agent velocity must be finite with shape (3,)")
    action_limit = params.acceleration_limit
    if previous_action is not None:
        previous_action = np.asarray(previous_action, dtype=float)
        if previous_action.shape != (3,) or not np.all(np.isfinite(previous_action)):
            raise ValueError("previous action must be finite with shape (3,)")
        delta = params.acceleration_rate_limit * bounds.sample_period
        lower = np.maximum(-params.acceleration_limit, previous_action - delta)
        upper = np.minimum(params.acceleration_limit, previous_action + delta)
        action_limit = np.maximum(np.abs(lower), np.abs(upper))
    drag = float(np.max(params.actual_drag))
    control_wind = float(
        np.linalg.norm(params.control_effectiveness * action_limit)
        + np.linalg.norm(params.wind_acceleration)
    )
    velocity_error = np.sqrt(3.0) * bounds.velocity_error_inf
    initial_true_velocity = float(np.linalg.norm(measured_velocity)) + velocity_error
    nominal_sample = drag * initial_true_velocity + control_wind
    denominator = 1.0 - drag * bounds.sample_period
    if denominator <= 0.0:
        raise ValueError("sample period is too large for the local drag bound")
    true_interval = (
        drag * initial_true_velocity
        + control_wind
        + np.sqrt(3.0) * bounds.process_acceleration_inf
    ) / denominator
    return float(nominal_sample), float(true_interval)


def agent_sampled_data_acceleration_bounds(
    params: UAVParams,
    measured_velocity: Array,
    previous_action: Array,
    bounds: RobustSampledDataBounds,
) -> tuple[float, float]:
    """Cacheable nominal/true acceleration bounds for one measured agent."""

    return _local_agent_acceleration_bounds(
        params, measured_velocity, bounds, previous_action
    )


def _margin(
    measured_relative_position: Array,
    measured_relative_velocity: Array,
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
    *,
    alpha_1: float,
    alpha_2: float,
    previous_actions: Sequence[Array] | None = None,
    measured_agent_velocities: Sequence[Array] | None = None,
    acceleration_bounds: Sequence[tuple[float, float]] | None = None,
) -> HOCBFMarginBreakdown:
    """Return a linear-QP-compatible global-action margin.

    ``params`` contains one UAV for an obstacle row and two UAVs for a pairwise
    row.  The use of global action bounds avoids an action norm on the right
    side, so the tightened online constraint remains affine in the commands.
    """

    if len(params) not in {1, 2}:
        raise ValueError("margin requires one obstacle agent or two pair agents")
    if previous_actions is not None and len(previous_actions) != len(params):
        raise ValueError("previous-action count must match the margin agents")
    if measured_agent_velocities is not None and len(measured_agent_velocities) != len(params):
        raise ValueError("measured-velocity count must match the margin agents")
    if acceleration_bounds is not None and len(acceleration_bounds) != len(params):
        raise ValueError("acceleration-bound count must match the margin agents")
    if alpha_1 <= 0.0 or alpha_2 <= 0.0:
        raise ValueError("HOCBF rates must be positive")
    r_hat = np.asarray(measured_relative_position, dtype=float)
    w_hat = np.asarray(measured_relative_velocity, dtype=float)
    if r_hat.shape != (3,) or w_hat.shape != (3,):
        raise ValueError("relative position and velocity must have shape (3,)")
    if not np.all(np.isfinite(r_hat)) or not np.all(np.isfinite(w_hat)):
        raise ValueError("relative state must be finite")

    multiplicity = float(len(params))
    e_r = multiplicity * np.sqrt(3.0) * bounds.position_error_inf
    e_w = multiplicity * np.sqrt(3.0) * bounds.velocity_error_inf
    e_d = (
        multiplicity
        * np.sqrt(3.0)
        * bounds.process_acceleration_inf
    )
    r_norm = float(np.linalg.norm(r_hat))
    w_norm = float(np.linalg.norm(w_hat))
    if acceleration_bounds is not None:
        local_bounds = [
            (float(item[0]), float(item[1])) for item in acceleration_bounds
        ]
        if any(
            not np.isfinite(nominal)
            or not np.isfinite(true)
            or nominal < 0.0
            or true < nominal
            for nominal, true in local_bounds
        ):
            raise ValueError("precomputed acceleration bounds are invalid")
        nominal_agent_bounds = [item[0] for item in local_bounds]
        true_agent_bounds = [item[1] for item in local_bounds]
    elif measured_agent_velocities is None:
        nominal_agent_bounds = [
            _agent_nominal_acceleration_bound(
                item,
                bounds.velocity_norm_bound,
                None if previous_actions is None else previous_actions[index],
                bounds.sample_period,
            )
            for index, item in enumerate(params)
        ]
        true_agent_bounds = [
            _agent_true_acceleration_bound(
                item,
                bounds,
                None if previous_actions is None else previous_actions[index],
            )
            for index, item in enumerate(params)
        ]
    else:
        local_bounds = [
            _local_agent_acceleration_bounds(
                item,
                measured_agent_velocities[index],
                bounds,
                None if previous_actions is None else previous_actions[index],
            )
            for index, item in enumerate(params)
        ]
        nominal_agent_bounds = [item[0] for item in local_bounds]
        true_agent_bounds = [item[1] for item in local_bounds]
    nominal_relative_acceleration = float(sum(nominal_agent_bounds))
    true_relative_acceleration = float(sum(true_agent_bounds))
    drift_measurement_error = float(
        np.sqrt(3.0)
        * bounds.velocity_error_inf
        * sum(float(np.max(item.actual_drag)) for item in params)
    )
    beta = float(alpha_1 + alpha_2)
    gamma = float(alpha_1 * alpha_2)

    measurement = (
        4.0 * w_norm * e_w
        + 2.0 * e_w**2
        + 2.0
        * (
            e_r * nominal_relative_acceleration
            + (r_norm + e_r) * drift_measurement_error
        )
        + 2.0
        * beta
        * (e_r * w_norm + e_w * r_norm + e_r * e_w)
        + gamma * (2.0 * r_norm * e_r + e_r**2)
    )

    period = bounds.sample_period
    initial_r_bound = r_norm + e_r
    initial_w_bound = w_norm + e_w
    delta_w = true_relative_acceleration * period
    delta_r = initial_w_bound * period + 0.5 * true_relative_acceleration * period**2
    interval_r_bound = initial_r_bound + delta_r
    interval_w_bound = initial_w_bound + delta_w
    drift_change = float(
        period
        * sum(
            float(np.max(item.actual_drag)) * true_bound
            for item, true_bound in zip(params, true_agent_bounds)
        )
    )
    process = 2.0 * interval_r_bound * e_d
    intersample = (
        4.0 * interval_w_bound * delta_w
        + 2.0
        * (
            interval_r_bound * drift_change
            + nominal_relative_acceleration * delta_r
        )
        + 2.0
        * beta
        * (
            interval_r_bound * delta_w
            + interval_w_bound * delta_r
        )
        + 2.0 * gamma * interval_r_bound * delta_r
    )
    total = float(measurement + process + intersample)
    return HOCBFMarginBreakdown(
        measurement=float(measurement),
        process=float(process),
        intersample=float(intersample),
        total=total,
        relative_position_error_norm=float(e_r),
        relative_velocity_error_norm=float(e_w),
        relative_process_acceleration_norm=float(e_d),
        interval_position_norm_bound=float(interval_r_bound),
        interval_velocity_norm_bound=float(interval_w_bound),
        nominal_relative_acceleration_norm_bound=nominal_relative_acceleration,
        true_relative_acceleration_norm_bound=true_relative_acceleration,
    )


def pairwise_sampled_data_margin(
    measured_relative_position: Array,
    measured_relative_velocity: Array,
    first: UAVParams,
    second: UAVParams,
    bounds: RobustSampledDataBounds,
    *,
    alpha_1: float,
    alpha_2: float,
    previous_actions: tuple[Array, Array] | None = None,
    measured_agent_velocities: tuple[Array, Array] | None = None,
    acceleration_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> HOCBFMarginBreakdown:
    return _margin(
        measured_relative_position,
        measured_relative_velocity,
        (first, second),
        bounds,
        alpha_1=alpha_1,
        alpha_2=alpha_2,
        previous_actions=previous_actions,
        measured_agent_velocities=measured_agent_velocities,
        acceleration_bounds=acceleration_bounds,
    )


def obstacle_sampled_data_margin(
    measured_relative_position: Array,
    measured_velocity: Array,
    params: UAVParams,
    bounds: RobustSampledDataBounds,
    *,
    alpha_1: float,
    alpha_2: float,
    previous_action: Array | None = None,
    measured_agent_velocity: Array | None = None,
    acceleration_bounds: tuple[float, float] | None = None,
) -> HOCBFMarginBreakdown:
    return _margin(
        measured_relative_position,
        measured_velocity,
        (params,),
        bounds,
        alpha_1=alpha_1,
        alpha_2=alpha_2,
        previous_actions=None if previous_action is None else (previous_action,),
        measured_agent_velocities=(
            None if measured_agent_velocity is None else (measured_agent_velocity,)
        ),
        acceleration_bounds=(
            None if acceleration_bounds is None else (acceleration_bounds,)
        ),
    )


def velocity_sampled_data_margin(
    params: UAVParams,
    measured_velocity: Array,
    previous_action: Array,
    bounds: RobustSampledDataBounds,
    *,
    alpha: float,
    true_acceleration_bound: float | None = None,
) -> Array:
    """Per-axis margin for upper/lower relative-degree-one velocity CBFs."""

    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("velocity CBF rate must be finite and positive")
    if true_acceleration_bound is None:
        _, true_acceleration = _local_agent_acceleration_bounds(
            params, measured_velocity, bounds, previous_action
        )
    else:
        true_acceleration = float(true_acceleration_bound)
        if not np.isfinite(true_acceleration) or true_acceleration < 0.0:
            raise ValueError("true acceleration bound must be finite and non-negative")
    coefficient = np.abs(alpha - params.actual_drag)
    return (
        coefficient * bounds.velocity_error_inf
        + bounds.process_acceleration_inf
        + coefficient * true_acceleration * bounds.sample_period
    )


def robust_h_psi1_lower_bounds(
    measured_relative_position: Array,
    measured_relative_velocity: Array,
    safety_distance: float,
    position_error_norm: float,
    velocity_error_norm: float,
    *,
    alpha_1: float,
) -> tuple[float, float]:
    """Lower-bound true ``h`` and ``psi_1`` from one noisy relative state."""

    r_hat = np.asarray(measured_relative_position, dtype=float)
    w_hat = np.asarray(measured_relative_velocity, dtype=float)
    if r_hat.shape != (3,) or w_hat.shape != (3,):
        raise ValueError("relative state must have shape (3,)")
    if safety_distance <= 0.0 or alpha_1 <= 0.0:
        raise ValueError("safety distance and alpha_1 must be positive")
    if position_error_norm < 0.0 or velocity_error_norm < 0.0:
        raise ValueError("error norms must be non-negative")
    r_norm = float(np.linalg.norm(r_hat))
    w_norm = float(np.linalg.norm(w_hat))
    minimum_distance = max(0.0, r_norm - position_error_norm)
    h_lower = minimum_distance**2 - safety_distance**2
    dot_lower = float(r_hat @ w_hat) - (
        position_error_norm * w_norm
        + velocity_error_norm * r_norm
        + position_error_norm * velocity_error_norm
    )
    psi1_lower = 2.0 * dot_lower + alpha_1 * h_lower
    return float(h_lower), float(psi1_lower)


def rate_limited_action_bounds(
    previous_actions: Array,
    params: Sequence[UAVParams],
    sample_period: float,
) -> tuple[Array, Array]:
    """Return the augmented-state action box U(u_previous)."""

    previous = np.asarray(previous_actions, dtype=float)
    if previous.shape != (len(params), 3) or not np.all(np.isfinite(previous)):
        raise ValueError("previous actions must be finite with shape (N,3)")
    if not np.isfinite(sample_period) or sample_period <= 0.0:
        raise ValueError("sample period must be finite and positive")
    lower = []
    upper = []
    for action, item in zip(previous, params):
        delta = item.acceleration_rate_limit * sample_period
        lower.append(np.maximum(-item.acceleration_limit, action - delta))
        upper.append(np.minimum(item.acceleration_limit, action + delta))
    return np.concatenate(lower), np.concatenate(upper)


def certify_pointwise_rate_feasibility(
    matrix: Array,
    constraint_lower: Array,
    robust_margins: Array,
    previous_actions: Array,
    params: Sequence[UAVParams],
    sample_period: float,
    *,
    tolerance: float = 1e-9,
) -> PointwiseFeasibilityCertificate:
    """Maximize the minimum robust HOCBF residual over the dynamic input box.

    The certificate is exact for the supplied linear rows at the current sample.
    It is not, by itself, a recursive-feasibility certificate for future states.
    """

    matrix = np.asarray(matrix, dtype=float)
    lower_constraints = np.asarray(constraint_lower, dtype=float)
    margins = np.asarray(robust_margins, dtype=float)
    action_lower, action_upper = rate_limited_action_bounds(
        previous_actions, params, sample_period
    )
    if matrix.ndim != 2 or matrix.shape[1] != action_lower.size:
        raise ValueError("constraint matrix has an invalid shape")
    if lower_constraints.shape != (matrix.shape[0],) or margins.shape != (
        matrix.shape[0],
    ):
        raise ValueError("constraint lower bounds and margins must match rows")
    if not all(
        np.all(np.isfinite(item))
        for item in (matrix, lower_constraints, margins)
    ):
        raise ValueError("feasibility inputs must be finite")
    if np.any(margins < 0.0):
        raise ValueError("robust margins must be non-negative")
    if matrix.shape[0] == 0:
        witness = 0.5 * (action_lower + action_upper)
        return PointwiseFeasibilityCertificate(
            feasible=True,
            maximum_minimum_residual=float("inf"),
            witness_action=witness,
            action_lower=action_lower,
            action_upper=action_upper,
            solver_message="no HOCBF rows",
        )

    tightened = lower_constraints + margins
    variable_count = action_lower.size
    # A u - b >= eta  <=>  -A u + eta <= -b.
    inequality = np.hstack(
        [-matrix, np.ones((matrix.shape[0], 1), dtype=float)]
    )
    objective = np.zeros(variable_count + 1)
    objective[-1] = -1.0
    variable_bounds = list(zip(action_lower, action_upper)) + [(None, None)]
    result = linprog(
        objective,
        A_ub=inequality,
        b_ub=-tightened,
        bounds=variable_bounds,
        method="highs",
    )
    if not result.success or result.x is None:
        return PointwiseFeasibilityCertificate(
            feasible=False,
            maximum_minimum_residual=float("-inf"),
            witness_action=np.full(variable_count, np.nan),
            action_lower=action_lower,
            action_upper=action_upper,
            solver_message=str(result.message),
        )
    residual = float(result.x[-1])
    return PointwiseFeasibilityCertificate(
        feasible=bool(residual >= -tolerance),
        maximum_minimum_residual=residual,
        witness_action=np.asarray(result.x[:-1], dtype=float),
        action_lower=action_lower,
        action_upper=action_upper,
        solver_message=str(result.message),
    )
