"""Handoff state/action alignment: specification, audit and sensitivity.

What the code actually does
---------------------------
``CertifiedBackupHandoff.valid`` (``wp2_backup_plan.py:144``) accepts a
replacement only if its first tube centre, first tube radii and first nominal
command match the source plan's values at the handoff step, each compared with
``numpy.allclose(..., rtol=0.0, atol=1e-12)`` — an **absolute, componentwise**
tolerance of ``1e-12``.  The manuscript text states ``1e-10``
(``main.tex:191,235``); that is a documentation error, and the discrepancy is
reported rather than quietly aligned.

Two further, distinct tolerances exist and must not be conflated with the
alignment tolerance:

* ``1e-10`` — the *certificate arithmetic* slack used throughout the geometry,
  magnitude, slew and terminal comparisons (for example
  ``wp2_backup_plan.py:130,243``, ``multi_uav.py:3128``);
* ``1e-12`` — the alignment tolerance above, and the executor's
  measurement/previous-action identity checks.

Why the alignment tolerance is not load-bearing
-----------------------------------------------
A replacement is constructed *from the source plan's own stored arrays*: the
builder passes ``source_plan.center_states[handoff_step]`` as the initial
measurement, ``source_plan.tube_p_radii[handoff_step]`` as the inherited tube
radii and ``source_plan.nominal_actions[handoff_step]`` as the fixed first
command, and the generator copies each through unchanged.  The alignment
residual is therefore expected to be **exactly zero**, not merely small.  The
audit below measures it instead of assuming it.

The theorem's requirement is exact identity of the handed-over state and
command; the implementation's tolerance exists only to make a floating-point
comparison well posed.  This module quantifies both facts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


#: The absolute componentwise alignment tolerance in the reference implementation.
IMPLEMENTED_ALIGNMENT_ATOL = 1e-12

#: The certificate arithmetic slack. Distinct from the alignment tolerance.
CERTIFICATE_ARITHMETIC_SLACK = 1e-10

#: Predefined sweep. Chosen around the implemented value and spanning exact
#: equality up to tolerances far looser than any plausible rounding error.
TOLERANCE_SWEEP: tuple[float, ...] = (
    0.0,
    1e-15,
    1e-14,
    1e-12,
    1e-10,
    1e-8,
    1e-7,
    1e-6,
)

#: Perturbations injected into the handed-over state and command to measure how
#: much a loosened tolerance would actually cost in certificate margin.
PERTURBATION_SWEEP: tuple[float, ...] = (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4)


@dataclass(frozen=True)
class AlignmentResidual:
    """Componentwise misalignment between a replacement and its source step."""

    state_inf: float
    radii_inf: float
    action_inf: float

    @property
    def worst(self) -> float:
        return max(self.state_inf, self.radii_inf, self.action_inf)

    def accepted_at(self, atol: float) -> bool:
        """Reproduce ``numpy.allclose(..., rtol=0.0, atol=atol)`` semantics."""

        return self.worst <= atol

    def as_dict(self) -> dict[str, float]:
        return {
            "state_inf": self.state_inf,
            "radii_inf": self.radii_inf,
            "action_inf": self.action_inf,
            "worst_inf": self.worst,
        }


def alignment_residual(handoff: Any) -> AlignmentResidual:
    """Measure the actual misalignment of a constructed handoff."""

    source = handoff.source_plan
    replacement = handoff.replacement_plan
    step = handoff.handoff_step
    return AlignmentResidual(
        state_inf=float(
            np.max(np.abs(replacement.center_states[0] - source.center_states[step]))
        ),
        radii_inf=float(
            np.max(np.abs(replacement.tube_p_radii[0] - source.tube_p_radii[step]))
        ),
        action_inf=float(
            np.max(np.abs(replacement.nominal_actions[0] - source.nominal_actions[step]))
        ),
    )


def certificate_margins(plan: Any) -> dict[str, float]:
    """The margins a tolerance change could plausibly move."""

    return {
        "minimum_pairwise_clearance_m": float(plan.minimum_pair_clearance),
        "minimum_obstacle_clearance_m": float(plan.minimum_obstacle_clearance),
        "minimum_velocity_clearance_mps": float(plan.minimum_velocity_clearance),
        "minimum_action_clearance_mps2": float(plan.minimum_action_clearance),
        "minimum_slew_clearance_mps2": float(plan.minimum_slew_clearance),
        "horizon_steps": int(plan.horizon_steps),
        "valid": bool(plan.valid),
        "reason": str(plan.reason),
    }


def acceptance_table(
    residuals: Sequence[AlignmentResidual],
    sweep: Sequence[float] = TOLERANCE_SWEEP,
) -> list[dict[str, Any]]:
    """Acceptance and false-rejection indicators across the tolerance sweep."""

    rows: list[dict[str, Any]] = []
    for atol in sweep:
        accepted = sum(1 for residual in residuals if residual.accepted_at(atol))
        rows.append(
            {
                "alignment_atol": atol,
                "handoffs": len(residuals),
                "accepted": accepted,
                "rejected": len(residuals) - accepted,
                "acceptance_fraction": (accepted / len(residuals)) if residuals else float("nan"),
                # A rejection at a tolerance at least as loose as the implemented
                # one, given an exactly aligned construction, would be a false
                # rejection caused purely by the numerical comparison.
                "false_rejection_indicator": (
                    atol >= IMPLEMENTED_ALIGNMENT_ATOL and accepted < len(residuals)
                ),
            }
        )
    return rows


def margin_delta(perturbed: dict[str, float], nominal: dict[str, float]) -> dict[str, float]:
    """Signed change in each certificate margin caused by a perturbation."""

    return {
        key: float(perturbed[key] - nominal[key])
        for key in (
            "minimum_pairwise_clearance_m",
            "minimum_obstacle_clearance_m",
            "minimum_velocity_clearance_mps",
            "minimum_action_clearance_mps2",
            "minimum_slew_clearance_mps2",
        )
    }


__all__ = [
    "CERTIFICATE_ARITHMETIC_SLACK",
    "IMPLEMENTED_ALIGNMENT_ATOL",
    "PERTURBATION_SWEEP",
    "TOLERANCE_SWEEP",
    "AlignmentResidual",
    "acceptance_table",
    "alignment_residual",
    "certificate_margins",
    "margin_delta",
]
