"""Public replication campaign: conditions, trajectory archiving, integrity.

The frozen protected campaign stores per-case metrics and planner-attempt
telemetry but **not** state trajectories, so its results cannot be independently
recomputed from raw data — only trusted. That is the single largest artifact gap
the assessment identifies, and closing it is the point of this campaign.

Fidelity
--------
The five primary condition definitions are imported *verbatim* from the frozen
protected runner rather than reimplemented, so a replication cannot silently
drift from the campaign it replicates. If the protected runner's
``_condition_kwargs`` ever changed, the protected implementation hash would
change with it and the protected-protocol tests would fail first.

What is archived
----------------
Enough for a third party to recompute every headline claim from raw data
instead of trusting the reported metrics:

* ``states`` — the **true** simulated state, from which pairwise and obstacle
  separation are recomputed independently of the reported barrier values;
* ``measured_states`` — what the controller actually saw;
* ``actions_applied`` — from which acceleration-magnitude and command-slew
  feasibility are recomputed;
* ``pairwise_barriers`` / ``obstacle_barriers`` — the simulator's own values, so
  an independent recomputation can be cross-checked against them;
* ``safety_solve_ms`` / ``backup_plan_build_ms`` — raw per-sample timing, not
  summary statistics;
* ``backup_plan_available``, ``safety_fallback``, ``safety_deadline_miss`` and
  the mission-admission flags — the per-sample failure record.

Trajectories are stored as float32. Positions are of order metres and the
smallest quantity any claim depends on is a clearance of order millimetres, so
float32 (about seven significant digits) is ample for independent verification.
Exact bitwise reproduction is obtained by re-running the recorded seed, which is
deterministic and covered by ``tests/test_reproducibility.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np


#: The five primary conditions of the protected campaign, in reporting order.
PRIMARY_CONDITIONS: tuple[str, ...] = ("P", "N", "D0", "L_DR", "L_CE")

#: Human-readable labels, matching the manuscript.
CONDITION_LABELS: dict[str, str] = {
    "P": "Proposed retained-backup architecture",
    "N": "Nominal route tracking, safety disabled",
    "D0": "Independent one-command stopping backup",
    "L_DR": "Equal-responsibility robust HOCBF",
    "L_CE": "Adapted acceleration-level circulation HOCBF",
}

#: Arrays written to every trajectory archive, and why each is needed.
ARCHIVED_ARRAYS: dict[str, str] = {
    "states": "true simulated state; recompute separation independently",
    "measured_states": "what the controller saw",
    "actions_applied": "recompute magnitude and slew feasibility",
    "pairwise_barriers": "simulator's own pairwise barrier values",
    "obstacle_barriers": "simulator's own obstacle barrier values",
    "safety_solve_ms": "raw per-sample online control time",
    "backup_plan_build_ms": "raw per-sample planning work",
    "backup_plan_available": "per-sample retained-continuation record",
    "safety_fallback": "per-sample uncertified-fallback record",
    "safety_deadline_miss": "per-sample deadline record",
    "mission_action_admitted": "per-sample candidate installation record",
    "mission_action_plan_certified": "per-sample candidate certification record",
}


def load_protected_conditions() -> Any:
    """Import the frozen protected runner read-only, for its condition definitions.

    The module is imported, never executed as a script and never modified. Its
    ``main()`` is guarded by ``if __name__ == "__main__"``.
    """

    root = Path(__file__).resolve().parents[2]
    path = root / "run_wp2_manuscript_protected.py"
    spec = importlib.util.spec_from_file_location(
        "_protected_conditions_readonly", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the protected runner at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_protected_conditions_readonly"] = module
    spec.loader.exec_module(module)
    return module


def condition_kwargs(
    protected: Any, condition: str, controller: Mapping[str, Any]
) -> tuple[bool, bool, dict[str, Any]]:
    """Return ``(safety_enabled, legacy_route, simulate_kwargs)`` for a condition."""

    if condition not in PRIMARY_CONDITIONS:
        raise ValueError(f"unknown primary condition {condition!r}")
    return protected._condition_kwargs(condition, {"controller": dict(controller)})


# --------------------------------------------------------------------------
# Trajectory archiving
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchiveEntry:
    """Manifest record for one archived trajectory."""

    path: str
    case_id: str
    condition: str
    bytes: int
    sha256: str
    control_samples: int
    agents: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "case_id": self.case_id,
            "condition": self.condition,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "control_samples": self.control_samples,
            "agents": self.agents,
        }


def archive_trajectory(
    result: Any, destination: Path, *, case_id: str, condition: str, relative_to: Path
) -> ArchiveEntry:
    """Write one compressed trajectory archive and return its manifest entry."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    for name in ARCHIVED_ARRAYS:
        value = np.asarray(getattr(result, name))
        payload[name] = value if value.dtype == bool else value.astype(np.float32)
    with destination.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    raw = destination.read_bytes()
    return ArchiveEntry(
        path=str(destination.relative_to(relative_to)).replace("\\", "/"),
        case_id=case_id,
        condition=condition,
        bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        control_samples=int(np.asarray(result.safety_solve_ms).size),
        agents=int(np.asarray(result.states).shape[1]),
    )


def verify_archive(path: Path, entry: Mapping[str, Any]) -> list[str]:
    """Return the problems found when checking one archive against its manifest."""

    problems: list[str] = []
    if not path.is_file():
        return [f"missing: {entry['path']}"]
    raw = path.read_bytes()
    if len(raw) != int(entry["bytes"]):
        problems.append(f"size mismatch: {entry['path']}")
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        problems.append(f"sha256 mismatch: {entry['path']}")
    with np.load(path) as archive:
        for name in ARCHIVED_ARRAYS:
            if name not in archive:
                problems.append(f"{entry['path']} lacks array {name!r}")
    return problems


# --------------------------------------------------------------------------
# Independent recomputation from raw trajectories
# --------------------------------------------------------------------------


def recompute_from_trajectory(
    path: Path, *, minimum_separation: float, obstacles: list[dict] | None = None
) -> dict[str, Any]:
    """Recompute the safety-relevant claims from an archive alone.

    This is the point of archiving trajectories: the headline safety statement
    can be checked without trusting the reported metrics, by recomputing true
    pairwise separation directly from the stored true state.
    """

    with np.load(path) as archive:
        states = np.asarray(archive["states"], dtype=float)
        applied = np.asarray(archive["actions_applied"], dtype=float)
        available = np.asarray(archive["backup_plan_available"], dtype=bool)
        fallback = np.asarray(archive["safety_fallback"], dtype=bool)
        control_ms = np.asarray(archive["safety_solve_ms"], dtype=float)

    steps, agents, _ = states.shape
    positions = states[:, :, :3]
    minimum_pair_distance = np.inf
    for first in range(agents):
        for second in range(first + 1, agents):
            distance = np.linalg.norm(
                positions[:, first, :] - positions[:, second, :], axis=1
            )
            minimum_pair_distance = min(minimum_pair_distance, float(distance.min()))

    minimum_obstacle_clearance = np.inf
    for obstacle in obstacles or []:
        centre = np.asarray(obstacle["center"], dtype=float)
        radius = float(obstacle["effective_radius"])
        distance = np.linalg.norm(positions - centre[None, None, :], axis=2) - radius
        minimum_obstacle_clearance = min(
            minimum_obstacle_clearance, float(distance.min())
        )

    return {
        "control_samples": int(steps),
        "agents": int(agents),
        "minimum_true_pairwise_distance_m": minimum_pair_distance,
        "required_minimum_separation_m": float(minimum_separation),
        "pairwise_separation_respected": bool(
            minimum_pair_distance >= minimum_separation - 1e-9
        ),
        "minimum_true_obstacle_clearance_m": (
            minimum_obstacle_clearance
            if np.isfinite(minimum_obstacle_clearance)
            else None
        ),
        "obstacle_separation_respected": (
            bool(minimum_obstacle_clearance >= -1e-9)
            if np.isfinite(minimum_obstacle_clearance)
            else None
        ),
        "maximum_applied_acceleration_mps2": float(np.max(np.abs(applied))),
        "retained_continuation_always_available": bool(available.all()),
        "uncertified_fallback_samples": int(np.count_nonzero(fallback)),
        "maximum_online_control_ms": float(control_ms.max()),
        "control_samples_above_20ms": int(np.count_nonzero(control_ms > 20.0)),
    }


__all__ = [
    "ARCHIVED_ARRAYS",
    "ArchiveEntry",
    "CONDITION_LABELS",
    "PRIMARY_CONDITIONS",
    "archive_trajectory",
    "condition_kwargs",
    "load_protected_conditions",
    "recompute_from_trajectory",
    "verify_archive",
]
