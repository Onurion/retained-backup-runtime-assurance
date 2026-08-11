"""Retention fault injection: does keeping the certified suffix actually matter?

Roadmap item R-12. The paper's headline claim is that retaining an executable
certified continuation is what preserves the ability to act when online
replanning is late, stale or infeasible. Until now that claim rested on the
theorem and on the architecture's construction. No experiment isolated it,
because *every* arm in every campaign inherits the retained suffix -- including
the predictive-scheduling ablation, whose two arms therefore cannot separate
retention at all.

This module supplies the missing arm. Two configurations differ in exactly one
respect:

``retained``
    The deployed architecture. When no freshly certified plan is available at a
    replanning point, the previously certified suffix is still executable and
    the vehicle keeps flying it.

``solve_dependent``
    Identical planner, identical certificate, identical scenario, identical
    fault schedule -- but the suffix is *not* carried across a replanning point.
    At each designated point a freshly certified plan is required. If none is
    available, no certified command exists and the run stops, recording the
    loss.

The comparison is only meaningful if the faults are identical in both arms, so
the fault schedule is generated from the case seed alone and replayed. It is
deterministic and does not consult the clock.

Nothing here modifies ``src/ma_isrl``; the frozen executor is driven from
outside, exactly as in the SITL harness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

Array = np.ndarray

#: The two arms. Only ``carries_suffix`` differs.
ARMS: dict[str, dict[str, Any]] = {
    "retained": {
        "carries_suffix": True,
        "description": (
            "deployed architecture: a certified suffix remains executable across "
            "a failed or skipped replanning attempt"
        ),
    },
    "solve_dependent": {
        "carries_suffix": False,
        "description": (
            "identical planner and certificate, but a fresh certified plan is "
            "required at each replanning point; a failed attempt leaves no "
            "certified command"
        ),
    },
}

#: The injected fault. There is exactly one.
#:
#: An earlier version drew from three labelled kinds -- skipped, late and
#: infeasible -- but all three entered the same branch and produced identical
#: behaviour, because from the controller's point of view they are the same
#: event: at this replanning point no freshly certified plan is available. The
#: taxonomy described a distinction the experiment did not make, so it is gone.
#: Modelling the three separately would need a planner that can return late with
#: a plan certified for a state that has passed, which is a different experiment.
FAULT_KINDS = (
    "none",
    "attempt_unavailable",   # no freshly certified plan exists at this point
)

#: Outcomes a run can end in.
RETENTION_OUTCOMES = (
    "completed",
    "lost_certified_command",
    "plan_unavailable",
)


@dataclass(frozen=True)
class FaultSchedule:
    """A deterministic, replayable sequence of planning faults.

    Generated from the case seed only, so both arms of a pair receive exactly
    the same disturbances at exactly the same samples. Nothing here depends on
    wall-clock time, which is what makes the comparison reproducible.

    Schedules are also **nested across fault rates**. One uniform draw per
    replanning point is taken from the case seed, and a point is faulty at rate
    ``r`` exactly when its draw falls below ``r``. Every fault present at a lower
    rate is therefore still present at a higher one, and raising the rate only
    adds faults. Drawing each rate independently would leave the trend across
    rates confounded with *where* the faults happen to fall; nesting makes it a
    dose response on one schedule.
    """

    replanning_period: int
    kinds: tuple[str, ...]
    draws: tuple[float, ...] = ()

    @classmethod
    def build(cls, seed: int, horizon: int, replanning_period: int,
              fault_rate: float) -> "FaultSchedule":
        rng = np.random.default_rng(seed)
        points = max(1, horizon // replanning_period)
        # The draws depend on the seed alone, never on the rate, which is what
        # makes the schedules nested.
        draws = tuple(float(value) for value in rng.random(points))
        kinds = tuple(
            "attempt_unavailable" if draw < fault_rate else "none"
            for draw in draws
        )
        return cls(replanning_period=replanning_period, kinds=kinds, draws=draws)

    def at(self, step: int) -> str | None:
        """The fault active at ``step``, or ``None`` if it is not a replan point."""

        if step == 0 or step % self.replanning_period:
            return None
        index = step // self.replanning_period - 1
        if index >= len(self.kinds):
            return None
        return self.kinds[index]

    @property
    def fault_count(self) -> int:
        return sum(1 for kind in self.kinds if kind != "none")

    def as_dict(self) -> dict[str, Any]:
        return {
            "replanning_period": self.replanning_period,
            "planning_points": len(self.kinds),
            "faults": self.fault_count,
            "kinds": list(self.kinds),
            "nested": True,
        }


def classify(record: dict[str, Any]) -> str:
    if not record.get("plan_valid", True):
        return "plan_unavailable"
    if record.get("lost_command_step") is not None:
        return "lost_certified_command"
    return "completed"


def arm_is_matched(first: str, second: str) -> bool:
    """The two arms must differ in exactly one declared property."""

    a, b = ARMS[first], ARMS[second]
    differing = [
        key for key in a
        if key != "description" and a[key] != b[key]
    ]
    return differing == ["carries_suffix"]
