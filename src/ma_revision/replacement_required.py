"""Frozen helpers for the replacement-required retained-backup ablation.

This experiment is deliberately separate from the protected and holdout
campaigns.  The initial plan reaches an intermediate safe hover.  A final goal
is released after takeoff and can only be reached by installing a separately
constructed, exactly aligned replacement.  A later planning opportunity is
then made unavailable to isolate whether the installed suffix is retained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ma_isrl import MultiUAVScenario, default_multi_uav_params

Array = np.ndarray


ARMS: dict[str, dict[str, Any]] = {
    "retained_replacement": {
        "install_candidate": True,
        "carry_suffix_at_later_unavailability": True,
    },
    "solve_dependent": {
        "install_candidate": True,
        "carry_suffix_at_later_unavailability": False,
    },
    "retained_no_replacement": {
        "install_candidate": False,
        "carry_suffix_at_later_unavailability": True,
    },
}


@dataclass(frozen=True)
class StagedCase:
    case_id: str
    scenario_seed: int
    noise_seed: int
    agent_count: int
    scenario: MultiUAVScenario
    params: tuple
    intermediate_targets: Array


def build_staged_case(
    scenario_seed: int, noise_seed: int, agent_count: int
) -> StagedCase:
    """Create separated parallel lanes with a seeded but bounded geometry.

    The geometry avoids introducing a new coordination benchmark: this ablation
    isolates plan replacement and retention.  Seeded offsets prevent the result
    from depending on one perfectly symmetric drawing.
    """

    if agent_count not in (2, 4):
        raise ValueError("replacement-required cases use two or four agents")
    rng = np.random.default_rng(int(scenario_seed))
    initial_rng = np.random.default_rng(int(noise_seed))
    start_x = float(rng.uniform(-2.10, -1.90))
    travel = float(rng.uniform(3.90, 4.10))
    intermediate_advance = float(rng.uniform(0.95, 1.05))
    lane_spacing = float(rng.uniform(1.50, 1.65))
    altitude = float(rng.uniform(1.40, 1.80))
    lanes = lane_spacing * (np.arange(agent_count) - 0.5 * (agent_count - 1))
    positions = np.column_stack(
        [np.full(agent_count, start_x), lanes, np.full(agent_count, altitude)]
    )
    goals = positions.copy()
    goals[:, 0] += travel
    intermediate = positions.copy()
    intermediate[:, 0] += intermediate_advance
    scenario = MultiUAVScenario(
        name=f"replacement_required_n{agent_count}_{scenario_seed}",
        initial_positions=positions,
        initial_velocities=initial_rng.uniform(-0.02, 0.02, size=(agent_count, 3)),
        goal_positions=goals,
        vehicle_radius=0.30,
        separation_margin=0.15,
        coordinated_cohorts=(tuple(range(agent_count)),),
    )
    return StagedCase(
        case_id=f"rr_n{agent_count}_{scenario_seed}",
        scenario_seed=int(scenario_seed),
        noise_seed=int(noise_seed),
        agent_count=int(agent_count),
        scenario=scenario,
        params=default_multi_uav_params(agent_count),
        intermediate_targets=intermediate,
    )


def matched_retention_arms() -> bool:
    """The causal pair may differ only in later suffix retention."""

    first = ARMS["retained_replacement"]
    second = ARMS["solve_dependent"]
    differing = [key for key in first if first[key] != second[key]]
    return differing == ["carry_suffix_at_later_unavailability"]


def replacement_is_aligned(source, handoff) -> bool:
    """Check the state, tube and preceding-command handoff identities."""

    if not handoff.valid:
        return False
    step = int(handoff.handoff_step)
    candidate = handoff.replacement_plan
    return bool(
        np.allclose(candidate.center_states[0], source.center_states[step])
        and np.allclose(candidate.tube_p_radii[0], source.tube_p_radii[step])
        and np.allclose(
            candidate.nominal_actions[0], source.nominal_actions[step]
        )
    )
