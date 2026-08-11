"""Executable contract for certified coordinated backup-plan execution."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .multi_uav import MultiUAVScenario
from .single_uav import UAVParams
from .wp2_backup_plan import FiniteHorizonBackupPlan
from .wp2_theory import RobustSampledDataBounds


Array = NDArray[np.float64]


@dataclass(frozen=True)
class HybridBackupContract:
    """Machine-checkable premises of the hybrid tube safety theorem."""

    admitted: bool
    reasons: tuple[str, ...]
    minimum_radius_recurrence_margin: float
    minimum_initial_measurement_margin: float
    terminal_containment_margin: float
    terminal_slew_margin: float
    first_command_slew_margin: float
    replacement_command_mismatch: float = 0.0


def _measurement_radius(axis_certificate, bounds: RobustSampledDataBounds) -> float:
    corners = product((-1.0, 1.0), repeat=2)
    radii = np.array([bounds.position_error_inf, bounds.velocity_error_inf])
    return max(
        float(
            np.sqrt(
                (np.asarray(signs) * radii)
                @ axis_certificate.lyapunov_matrix
                @ (np.asarray(signs) * radii)
            )
        )
        for signs in corners
    )


def audit_hybrid_backup_plan(
    plan: FiniteHorizonBackupPlan,
    initial_measured_states: Array,
    previous_actions: Array,
    scenario: MultiUAVScenario,
    params: Sequence[UAVParams],
    bounds: RobustSampledDataBounds,
    *,
    tolerance: float = 1e-10,
    expected_first_command: Array | None = None,
) -> HybridBackupContract:
    """Audit the stored numerical premises used by the hybrid safety proof."""

    measured = np.asarray(initial_measured_states, dtype=float)
    previous = np.asarray(previous_actions, dtype=float)
    count = scenario.agent_count
    reasons: list[str] = []
    if measured.shape != (count, 6) or previous.shape != (count, 3):
        raise ValueError("hybrid audit arrays must have shapes (N,6) and (N,3)")
    if len(params) != count:
        raise ValueError("hybrid audit requires one parameter set per agent")
    if not plan.valid or plan.terminal_certificate is None:
        reasons.append("plan or terminal certificate is invalid")
        return HybridBackupContract(
            False,
            tuple(reasons),
            -np.inf,
            -np.inf,
            -np.inf,
            -np.inf,
            -np.inf,
            np.inf,
        )
    if plan.center_states.shape != (plan.horizon_steps + 1, count, 6):
        reasons.append("center trajectory shape is inconsistent")
    if plan.tube_p_radii.shape != (plan.horizon_steps + 1, count, 3):
        reasons.append("tube-radius trajectory shape is inconsistent")
    if not 0 <= plan.mission_prefix_steps <= plan.horizon_steps:
        reasons.append("mission prefix lies outside the certified horizon")
    if not np.allclose(plan.center_states[0], measured, atol=tolerance, rtol=0.0):
        reasons.append("plan is not recentered on the current measurement")

    certificate = plan.terminal_certificate
    initial_margins: list[float] = []
    recurrence_margins: list[float] = []
    terminal_margins: list[float] = []
    terminal_slew_margins: list[float] = []
    for agent, agent_certificate in enumerate(certificate.agents):
        for axis, axis_certificate in enumerate(agent_certificate.axes):
            initial_margins.append(
                float(plan.tube_p_radii[0, agent, axis])
                - _measurement_radius(axis_certificate, bounds)
            )
            expected = (
                axis_certificate.contraction_factor
                * plan.tube_p_radii[:-1, agent, axis]
                + axis_certificate.disturbance_radius
            )
            recurrence_margins.extend(
                (plan.tube_p_radii[1:, agent, axis] - expected).tolist()
            )
            final_center_error = np.array(
                [
                    plan.center_states[-1, agent, axis]
                    - plan.anchors[agent, axis],
                    plan.center_states[-1, agent, 3 + axis],
                ]
            )
            center_radius = float(
                np.sqrt(
                    final_center_error
                    @ axis_certificate.lyapunov_matrix
                    @ final_center_error
                )
            )
            terminal_margins.append(
                axis_certificate.ellipsoid_radius
                - plan.tube_p_radii[-1, agent, axis]
                - center_radius
            )
            terminal_center_action = (
                agent_certificate.equilibrium_action[axis]
                - plan.velocity_gain * plan.center_states[-1, agent, 3 + axis]
            )
            terminal_slew_margins.append(
                params[agent].acceleration_rate_limit[axis]
                * bounds.sample_period
                - abs(
                    terminal_center_action
                    - plan.nominal_actions[-1, agent, axis]
                )
                - axis_certificate.slew_bound
            )

    first = plan.action(0, measured)
    rate_steps = np.vstack(
        [item.acceleration_rate_limit * bounds.sample_period for item in params]
    )
    first_slew_margin = float(np.min(rate_steps - np.abs(first - previous)))
    mismatch = 0.0
    if expected_first_command is not None:
        expected = np.asarray(expected_first_command, dtype=float)
        if expected.shape != (count, 3):
            raise ValueError("expected replacement command must have shape (N,3)")
        mismatch = float(np.max(np.abs(first - expected)))

    minimum_initial = min(initial_margins, default=-np.inf)
    minimum_recurrence = min(recurrence_margins, default=-np.inf)
    minimum_terminal = min(terminal_margins, default=-np.inf)
    minimum_terminal_slew = min(terminal_slew_margins, default=-np.inf)
    if minimum_initial < -tolerance:
        reasons.append("initial tube does not cover bounded measurement error")
    if minimum_recurrence < -tolerance:
        reasons.append("tube radii do not satisfy robust successor recurrence")
    if minimum_terminal < -tolerance:
        reasons.append("final tube is not contained in the terminal set")
    if minimum_terminal_slew < -tolerance:
        reasons.append("terminal handoff violates the robust slew reserve")
    if first_slew_margin < -tolerance:
        reasons.append("replacement first command violates the current slew box")
    if mismatch > tolerance:
        reasons.append("replacement does not reproduce the retained command")
    if not certificate.admitted or not all(
        item.invariant for item in certificate.agents
    ):
        reasons.append("terminal product set is not robustly invariant")
    if not np.allclose(plan.anchors, certificate.anchors, atol=tolerance, rtol=0.0):
        reasons.append("plan anchors and terminal anchors disagree")
    for value, label in (
        (plan.minimum_pair_clearance, "pairwise interval clearance"),
        (plan.minimum_obstacle_clearance, "obstacle interval clearance"),
        (plan.minimum_velocity_clearance, "velocity clearance"),
        (plan.minimum_action_clearance, "acceleration clearance"),
        (plan.minimum_slew_clearance, "slew clearance"),
    ):
        if np.isfinite(value) and value < -tolerance:
            reasons.append(f"negative {label}")

    return HybridBackupContract(
        admitted=not reasons,
        reasons=tuple(reasons),
        minimum_radius_recurrence_margin=float(minimum_recurrence),
        minimum_initial_measurement_margin=float(minimum_initial),
        terminal_containment_margin=float(minimum_terminal),
        terminal_slew_margin=float(minimum_terminal_slew),
        first_command_slew_margin=first_slew_margin,
        replacement_command_mismatch=mismatch,
    )
