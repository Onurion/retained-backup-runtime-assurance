"""Exact work model for one retained horizon expansion and one certification.

The manuscript uses the phrase "horizon expansion" as its unit of bounded
online planning work.  This module states precisely what that unit is and how
much work it and the subsequent certification perform, derived from the code
rather than asserted as an asymptotic class.

Reference implementation
------------------------
``ma_isrl.wp2_backup_plan._nominal_admission_plan_generator``:

* the expansion loop is ``for step in range(maximum_steps)`` at line 1341;
* each iteration ends at ``yield None`` (line 1544), or at the early
  ``yield None; break`` (lines 1542–1543) when terminal containment is first
  achieved;
* **one expansion is one iteration of that loop**: it selects the nominal
  command for one sample of the plan and propagates the tube centre by one
  sample;
* certification (lines 1546 onwards) runs **once**, after the final expansion,
  vectorised over every generated step, and returns the plan.

``IncrementalCoordinatedHandoffBuilder.advance`` (line 2241) calls ``next`` on
that generator at most ``expansion_quota`` times per control sample.  The
certification therefore executes inside the single ``advance`` call in which the
generator finishes; the quota bounds expansions, not certification.  This is a
deliberate disclosure, not a caveat added after the fact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExpansionWork:
    """Exact per-expansion check counts for ``agents`` vehicles."""

    agents: int
    obstacles: int

    @property
    def pairs(self) -> int:
        return self.agents * (self.agents - 1) // 2

    @property
    def pairwise_repulsion_entries(self) -> int:
        """``stopping_points[:, None, :] - stopping_points[None, :, :]``.

        The generator forms the full dense difference tensor each expansion, so
        the per-expansion pairwise cost is ``N**2`` entries, not ``N(N-1)/2``.
        """

        return self.agents * self.agents

    @property
    def obstacle_deficit_entries(self) -> int:
        return self.agents * self.obstacles

    @property
    def centre_propagation_entries(self) -> int:
        return self.agents * 6

    @property
    def total_entries(self) -> int:
        return (
            self.pairwise_repulsion_entries
            + self.obstacle_deficit_entries
            + self.centre_propagation_entries
        )


@dataclass(frozen=True)
class CertificationWork:
    """Exact certification check counts for a plan of ``horizon`` steps."""

    agents: int
    obstacles: int
    horizon: int

    @property
    def pairs(self) -> int:
        return self.agents * (self.agents - 1) // 2

    @property
    def interval_pairwise_checks(self) -> int:
        """Whole-interval pairwise clearances: one column per pair per step."""

        return self.horizon * self.pairs

    @property
    def interval_obstacle_checks(self) -> int:
        return self.horizon * self.agents * self.obstacles

    @property
    def interval_velocity_checks(self) -> int:
        return self.horizon * self.agents * 3

    @property
    def magnitude_checks(self) -> int:
        return self.horizon * self.agents * 3

    @property
    def slew_checks(self) -> int:
        return self.horizon * self.agents * 3

    @property
    def terminal_containment_checks(self) -> int:
        return self.horizon * self.agents * 3

    @property
    def terminal_rate_checks(self) -> int:
        return self.horizon * self.agents * 3

    @property
    def terminal_geometry_checks(self) -> int:
        return self.horizon * (self.pairs + self.agents * self.obstacles)

    @property
    def total_geometry_checks(self) -> int:
        return (
            self.interval_pairwise_checks
            + self.interval_obstacle_checks
            + self.terminal_geometry_checks
        )

    @property
    def total_terminal_checks(self) -> int:
        return (
            self.terminal_containment_checks
            + self.terminal_rate_checks
            + self.terminal_geometry_checks
        )

    @property
    def total_checks(self) -> int:
        return (
            self.interval_pairwise_checks
            + self.interval_obstacle_checks
            + self.interval_velocity_checks
            + self.magnitude_checks
            + self.slew_checks
            + self.total_terminal_checks
        )


def retained_state_entries(agents: int, maximum_steps: int) -> dict[str, int]:
    """Floating-point entries held by one suspended construction.

    The generator preallocates its arrays at ``maximum_steps`` and keeps them
    alive between control samples; this is the memory the retained planner state
    occupies while the certified suffix stays executable.
    """

    return {
        "centers": (maximum_steps + 1) * agents * 6,
        "tube_radii": (maximum_steps + 1) * agents * 3,
        "actions": maximum_steps * agents * 3,
        "action_clearance": maximum_steps * agents * 3,
        "slew_clearance": maximum_steps * agents * 3,
        "total_float64_entries": (
            (maximum_steps + 1) * agents * 9 + maximum_steps * agents * 9
        ),
    }


def retained_state_bytes(agents: int, maximum_steps: int) -> int:
    return 8 * retained_state_entries(agents, maximum_steps)["total_float64_entries"]


#: Every reason string a construction can return, taken verbatim from
#: ``_nominal_admission_plan_generator`` and ``build_finite_horizon_backup_plan``.
CANDIDATE_REJECTION_REASONS: tuple[str, ...] = (
    "affine feedback exhausts the acceleration limit",
    "admitted first action violates the acceleration reserve",
    "feedback leaves no slew authority after the admitted command",
    "planning deadline exceeded",
    "maximum horizon reached before terminal containment",
    "backup tube violates pairwise clearance",
    "backup tube violates obstacle clearance",
    "backup tube violates the velocity envelope",
    "backup tube violates the acceleration limit",
    "backup tube violates the acceleration slew limit",
)

#: Outcomes recorded per attempt by the execution loop for an incremental
#: construction (``multi_uav._coordinated_attempt_record``).
CANDIDATE_ATTEMPT_OUTCOMES: tuple[str, ...] = (
    "installed",
    "invalid",
    "late",
    "stale",
    "handoff_rejected",
    "suffix_reset_installed",
    "suffix_reset_rejected",
    "suffix_reset_invalid",
)


def work_report(agents: int, obstacles: int, horizon: int, maximum_steps: int = 300) -> dict[str, Any]:
    """Bundle the expansion, certification and memory model for one plan."""

    expansion = ExpansionWork(agents, obstacles)
    certification = CertificationWork(agents, obstacles, horizon)
    return {
        "agents": agents,
        "obstacles": obstacles,
        "horizon_steps": horizon,
        "per_expansion": {
            "pairwise_repulsion_entries": expansion.pairwise_repulsion_entries,
            "obstacle_deficit_entries": expansion.obstacle_deficit_entries,
            "centre_propagation_entries": expansion.centre_propagation_entries,
            "total_entries": expansion.total_entries,
        },
        "certification": {
            "interval_pairwise_checks": certification.interval_pairwise_checks,
            "interval_obstacle_checks": certification.interval_obstacle_checks,
            "interval_velocity_checks": certification.interval_velocity_checks,
            "magnitude_checks": certification.magnitude_checks,
            "slew_checks": certification.slew_checks,
            "terminal_containment_checks": certification.terminal_containment_checks,
            "terminal_rate_checks": certification.terminal_rate_checks,
            "terminal_geometry_checks": certification.terminal_geometry_checks,
            "total_geometry_checks": certification.total_geometry_checks,
            "total_terminal_checks": certification.total_terminal_checks,
            "total_checks": certification.total_checks,
        },
        "retained_state": retained_state_entries(agents, maximum_steps),
        "retained_state_bytes": retained_state_bytes(agents, maximum_steps),
        "note": (
            "Counts are exact element counts implied by the array shapes the "
            "reference implementation forms; they are not an asymptotic class. "
            "Pairwise work grows quadratically in the team size because no "
            "neighbour structure is exploited."
        ),
    }


__all__ = [
    "CANDIDATE_ATTEMPT_OUTCOMES",
    "CANDIDATE_REJECTION_REASONS",
    "CertificationWork",
    "ExpansionWork",
    "retained_state_bytes",
    "retained_state_entries",
    "work_report",
]
