"""Shared campaign machinery for the revision experiments.

Responsibilities:

* build a case from a seed with **complete route-generation telemetry**, so the
  attempted denominator is reported and not silently replaced by the
  preflight-approved numerator;
* run one matched row through the frozen ``ma_isrl`` simulator without
  modifying it;
* attach extended metrics and provenance.

The frozen simulator is imported, never edited: the protected campaign binds its
implementation identity to the SHA-256 of every ``src/ma_isrl/*.py`` file.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from time import perf_counter
from typing import Any, Mapping, Sequence

from .metrics import REPORTING_THRESHOLD_MS, extended_metrics


def load_runtime() -> dict[str, Any]:
    """Import the frozen simulator with single-threaded BLAS, as in the campaign."""

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    from ma_isrl import (  # noqa: PLC0415
        LearningParams,
        MultiUAVNoise,
        RobustSampledDataBounds,
        analyze_multi_uav,
        certify_hover_terminal_set,
        default_multi_uav_params,
        four_uav_intersection_scenario,
        four_uav_obstacle_scenario,
        randomized_four_uav_obstacle_case,
        randomized_four_uav_rrs_intersection_case,
        randomized_radial_uav_case,
        randomized_two_uav_crossing_case,
        randomized_two_uav_terminal_admissible_obstacle_case,
        simulate_multi_uav,
        terminal_admissible_four_uav_dense_start_case,
        terminal_admissible_two_uav_obstacle_case,
        two_uav_bottleneck_scenario,
        two_uav_crossing_scenario,
        two_uav_symmetric_scenario,
    )

    return locals()


# --------------------------------------------------------------------------
# Case specification
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CaseSpec:
    """One evaluation case: a scenario seed, a noise seed and a duration."""

    case_id: str
    agents: int
    family: str
    scenario_seed: int
    noise_seed: int
    duration_seconds: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


#: Randomized families supported by the frozen generators, keyed by team size.
RANDOMIZED_FAMILIES: dict[int, tuple[str, ...]] = {
    2: ("crossing", "terminal_admissible_obstacle"),
    4: ("rrs_intersection", "obstacle"),
    6: ("radial_intersection", "radial_obstacle"),
    8: ("radial_intersection", "radial_obstacle"),
}


def bounds_from(runtime: Mapping[str, Any], uncertainty: Mapping[str, float], scale: float = 1.0):
    return runtime["RobustSampledDataBounds"](
        position_error_inf=scale * float(uncertainty["position_error_inf_m"]),
        velocity_error_inf=scale * float(uncertainty["velocity_error_inf_mps"]),
        process_acceleration_inf=scale * float(uncertainty["process_acceleration_inf_mps2"]),
        sample_period=float(uncertainty["sample_period_seconds"]),
    )


def noise_from(runtime: Mapping[str, Any], uncertainty: Mapping[str, float], scale: float = 1.0):
    return runtime["MultiUAVNoise"](
        scale * float(uncertainty["position_error_inf_m"]),
        scale * float(uncertainty["velocity_error_inf_mps"]),
        scale * float(uncertainty["process_acceleration_inf_mps2"]),
    )


# --------------------------------------------------------------------------
# Route-contract generation with telemetry
# --------------------------------------------------------------------------


@dataclass
class RouteGenerationRecord:
    """Everything needed to report an honest route-generation denominator."""

    case_id: str
    agents: int
    family: str
    scenario_seed: int
    route_center_clearance_m: float | None
    generator_succeeded: bool = False
    generator_failure_reason: str = ""
    terminal_admitted: bool | None = None
    terminal_reasons: tuple[str, ...] = ()
    route_clearance_m: float | None = None
    route_admitted: bool | None = None
    admitted: bool = False
    rejection_reason: str = ""
    generation_ms: float = 0.0
    preflight_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["terminal_reasons"] = list(self.terminal_reasons)
        return payload


def _minimum_vehicle_inflated_waypoint_clearance(scenario: Any) -> float | None:
    import numpy as np  # local import keeps the module importable without numpy

    if not scenario.obstacles:
        return None
    values = [
        float(
            np.linalg.norm(waypoint - obstacle.center)
            - obstacle.effective_radius
            - scenario.vehicle_radius
        )
        for route in scenario.waypoints
        for waypoint in route
        for obstacle in scenario.obstacles
    ]
    return min(values) if values else None


def build_case(
    runtime: Mapping[str, Any],
    spec: CaseSpec,
    bounds: Any,
    *,
    route_center_clearance: float | None = 0.25,
    terminal_construction_slack: float = 0.02,
) -> tuple[Any, tuple[Any, ...] | None]:
    """Construct the scenario for ``spec`` using the frozen generators only."""

    seed = int(spec.scenario_seed)
    family = spec.family
    if family == "crossing":
        return runtime["randomized_two_uav_crossing_case"](seed)
    if family == "terminal_admissible_obstacle":
        return runtime["randomized_two_uav_terminal_admissible_obstacle_case"](
            seed,
            bounds=bounds,
            terminal_construction_slack=terminal_construction_slack,
            route_center_clearance=route_center_clearance,
        )
    if family == "rrs_intersection":
        return runtime["randomized_four_uav_rrs_intersection_case"](seed)
    if family == "obstacle":
        return runtime["randomized_four_uav_obstacle_case"](
            seed, route_center_clearance=route_center_clearance
        )
    if family in {"radial_intersection", "radial_obstacle"}:
        return runtime["randomized_radial_uav_case"](
            seed, spec.agents, with_obstacle=family.endswith("obstacle")
        )
    raise ValueError(f"unsupported randomized family {family!r}")


def generate_and_preflight(
    runtime: Mapping[str, Any],
    spec: CaseSpec,
    bounds: Any,
    *,
    route_center_clearance: float | None = 0.25,
    minimum_route_clearance_m: float = 0.25,
    terminal_construction_slack: float = 0.02,
) -> tuple[RouteGenerationRecord, Any, tuple[Any, ...] | None]:
    """Attempt one route contract and record why it was admitted or rejected.

    The returned record is the unit of the route-generation denominator: every
    attempt appears, whether or not the case reaches simulation.
    """

    record = RouteGenerationRecord(
        case_id=spec.case_id,
        agents=spec.agents,
        family=spec.family,
        scenario_seed=int(spec.scenario_seed),
        route_center_clearance_m=route_center_clearance,
    )
    started = perf_counter()
    try:
        scenario, params = build_case(
            runtime,
            spec,
            bounds,
            route_center_clearance=route_center_clearance,
            terminal_construction_slack=terminal_construction_slack,
        )
    except Exception as error:  # generator refuses the draw
        record.generation_ms = 1000.0 * (perf_counter() - started)
        record.generator_failure_reason = f"{type(error).__name__}: {error}"
        record.rejection_reason = "generator_failure"
        return record, None, None
    record.generation_ms = 1000.0 * (perf_counter() - started)
    record.generator_succeeded = True

    preflight_started = perf_counter()
    effective = (
        runtime["default_multi_uav_params"](spec.agents) if params is None else tuple(params)
    )
    certificate = runtime["certify_hover_terminal_set"](scenario, effective, bounds)
    record.terminal_admitted = bool(certificate.admitted)
    record.terminal_reasons = tuple(certificate.reasons)
    clearance = _minimum_vehicle_inflated_waypoint_clearance(scenario)
    record.route_clearance_m = clearance
    record.route_admitted = bool(
        clearance is None or clearance >= minimum_route_clearance_m - 1e-10
    )
    record.preflight_ms = 1000.0 * (perf_counter() - preflight_started)
    record.admitted = bool(record.terminal_admitted and record.route_admitted)
    if not record.admitted:
        record.rejection_reason = (
            "terminal_preflight_failure"
            if not record.terminal_admitted
            else "route_clearance_failure"
        )
    return record, scenario, effective


def route_generation_summary(
    records: Sequence[RouteGenerationRecord],
) -> dict[str, Any]:
    """Aggregate the attempted / admitted / rejected denominators."""

    reasons: dict[str, int] = {}
    for record in records:
        if not record.admitted:
            reasons[record.rejection_reason] = reasons.get(record.rejection_reason, 0) + 1
    attempted = len(records)
    admitted = sum(1 for record in records if record.admitted)
    return {
        "attempts": attempted,
        "admitted": admitted,
        "rejected": attempted - admitted,
        "admission_fraction": (admitted / attempted) if attempted else 0.0,
        "rejection_reasons": dict(sorted(reasons.items())),
        "generator_failures": sum(
            1 for record in records if not record.generator_succeeded
        ),
        "terminal_preflight_failures": sum(
            1 for record in records if record.terminal_admitted is False
        ),
        "route_clearance_failures": sum(
            1 for record in records if record.route_admitted is False
        ),
        "manual_exclusions": 0,
        "note": (
            "Every attempted seed appears in the denominator. No seed is "
            "discarded, replaced, reordered, or hand-selected."
        ),
    }


# --------------------------------------------------------------------------
# Row execution
# --------------------------------------------------------------------------


@dataclass
class RowResult:
    case_id: str
    condition: str
    agents: int
    family: str
    scenario_seed: int
    noise_seed: int
    duration_seconds: float
    metrics: dict[str, Any] | None = None
    extended: dict[str, Any] | None = None
    planner_attempts: list[dict[str, Any]] = field(default_factory=list)
    exception: str | None = None
    wall_seconds: float = 0.0
    #: Populated only when ``run_row(keep_result=True)``; never serialised.
    result: Any = field(default=None, repr=False, compare=False)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("result", None)
        return payload


def run_row(
    runtime: Mapping[str, Any],
    spec: CaseSpec,
    condition: str,
    simulate_kwargs: Mapping[str, Any],
    *,
    scenario: Any,
    params: Sequence[Any],
    bounds: Any,
    noise: Any,
    learning_kwargs: Mapping[str, Any],
    threshold_ms: float = REPORTING_THRESHOLD_MS,
    collect_attempts: bool = True,
    safety_enabled: bool = True,
    keep_result: bool = False,
) -> RowResult:
    """Run one matched row and return its metrics or its exception."""

    row = RowResult(
        case_id=spec.case_id,
        condition=condition,
        agents=spec.agents,
        family=spec.family,
        scenario_seed=int(spec.scenario_seed),
        noise_seed=int(spec.noise_seed),
        duration_seconds=float(spec.duration_seconds),
    )
    learning = runtime["LearningParams"](**dict(learning_kwargs))
    started = perf_counter()
    try:
        result = runtime["simulate_multi_uav"](
            scenario,
            duration=float(spec.duration_seconds),
            params=tuple(params),
            noise=noise,
            noise_seed=int(spec.noise_seed),
            safety_enabled=bool(safety_enabled),
            robust_sampled_data_bounds=bounds,
            learning=learning,
            **dict(simulate_kwargs),
        )
        base = runtime["analyze_multi_uav"](result)
        row.metrics = {key: float(value) for key, value in base.items()}
        row.extended = extended_metrics(result, base, threshold_ms=threshold_ms)
        if collect_attempts:
            row.planner_attempts = [
                asdict(attempt) for attempt in result.coordinated_planner_attempts
            ]
        if keep_result:
            # The caller archives raw trajectories; the reference is dropped as
            # soon as it has, so a long campaign does not accumulate them.
            row.result = result
    except Exception as error:
        row.exception = f"{type(error).__name__}: {error}"
    row.wall_seconds = perf_counter() - started
    return row


__all__ = [
    "CaseSpec",
    "RANDOMIZED_FAMILIES",
    "RouteGenerationRecord",
    "RowResult",
    "bounds_from",
    "build_case",
    "generate_and_preflight",
    "load_runtime",
    "noise_from",
    "route_generation_summary",
    "run_row",
]
