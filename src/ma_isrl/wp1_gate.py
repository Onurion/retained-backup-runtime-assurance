"""Frozen five-collection WP1 campaign for the single-UAV implementation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .single_uav import (
    LearningParams,
    analyze_results,
    randomized_obstacle_navigation_case,
    randomized_tracking_case,
    run_fitted_q_development_pilot,
    simulate,
)


RESULT_FIELDS = (
    "collection_id",
    "training_seed_start",
    "evaluation_set",
    "evaluation_seed",
    "condition",
    "integral_physical_cost",
    "final_position_error",
    "goal_reached_5cm",
    "minimum_barrier_h",
    "unsafe_region_fraction",
    "filter_intervention_fraction",
    "mean_filter_intervention_normalized",
    "safety_p99_solve_ms",
    "safety_max_solve_ms",
    "safety_fallback_fraction",
    "safety_deadline_miss_fraction",
)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_and_validate_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    starts = [int(seed) for seed in config["training_collection_starts"]]
    if len(starts) != 5 or len(set(starts)) != 5:
        raise ValueError("the final WP1 gate requires five unique collection starts")
    episode_count = int(config["episodes_per_collection"])
    training_seeds = {
        seed for start in starts for seed in range(start, start + episode_count)
    }
    hover = set(
        range(
            int(config["hover_evaluation_seeds"]["first"]),
            int(config["hover_evaluation_seeds"]["first"])
            + int(config["hover_evaluation_seeds"]["count"]),
        )
    )
    obstacle = set(
        range(
            int(config["obstacle_evaluation_seeds"]["first"]),
            int(config["obstacle_evaluation_seeds"]["first"])
            + int(config["obstacle_evaluation_seeds"]["count"]),
        )
    )
    if training_seeds & hover or training_seeds & obstacle or hover & obstacle:
        raise ValueError("training, hover, and obstacle seeds must be disjoint")
    if int(config["held_out_episodes_per_collection"]) != int(
        np.ceil(0.2 * episode_count)
    ):
        raise ValueError("held-out count must match the fitted-Q 20% episode split")
    if config["status"] != "frozen_before_execution":
        raise ValueError("refusing to run a config that was not frozen before execution")
    return config


class CampaignStore:
    """Small atomic store that permits deterministic resume after interruption."""

    def __init__(self, output: Path, config: dict[str, Any]) -> None:
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.checkpoints = output / "checkpoints"
        self.checkpoints.mkdir(exist_ok=True)
        self.results_path = output / "case_results.csv"
        self.training_path = output / "training_results.json"
        frozen_path = output / "frozen_config.json"
        if frozen_path.exists():
            existing = json.loads(frozen_path.read_text(encoding="utf-8"))
            if existing != config:
                raise RuntimeError("output directory belongs to a different frozen config")
        else:
            _atomic_json(frozen_path, config)
        self.rows: dict[tuple[str, int, str, int], dict[str, Any]] = {}
        if self.results_path.exists():
            with self.results_path.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    key = (
                        row["evaluation_set"],
                        int(row["evaluation_seed"]),
                        row["condition"],
                        int(row["collection_id"]),
                    )
                    self.rows[key] = row
        self.training: dict[str, Any] = {}
        if self.training_path.exists():
            self.training = json.loads(self.training_path.read_text(encoding="utf-8"))

    def save_row(self, row: dict[str, Any]) -> None:
        key = (
            str(row["evaluation_set"]),
            int(row["evaluation_seed"]),
            str(row["condition"]),
            int(row["collection_id"]),
        )
        self.rows[key] = row
        temporary = self.results_path.with_suffix(".csv.tmp")
        ordered = sorted(
            self.rows.values(),
            key=lambda item: (
                str(item["evaluation_set"]),
                int(item["collection_id"]),
                int(item["evaluation_seed"]),
                str(item["condition"]),
            ),
        )
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
            writer.writeheader()
            writer.writerows(ordered)
        temporary.replace(self.results_path)

    def has_row(
        self, evaluation_set: str, seed: int, condition: str, collection_id: int
    ) -> bool:
        return (evaluation_set, seed, condition, collection_id) in self.rows

    def save_training(self) -> None:
        _atomic_json(self.training_path, self.training)


def _result_row(
    *,
    collection_id: int,
    training_seed_start: int,
    evaluation_set: str,
    evaluation_seed: int,
    condition: str,
    metrics: dict[str, float],
) -> dict[str, Any]:
    return {
        "collection_id": collection_id,
        "training_seed_start": training_seed_start,
        "evaluation_set": evaluation_set,
        "evaluation_seed": evaluation_seed,
        "condition": condition,
        "integral_physical_cost": metrics["integral_physical_cost"],
        "final_position_error": metrics["final_position_error"],
        "goal_reached_5cm": metrics["goal_reached_5cm"],
        "minimum_barrier_h": metrics["minimum_barrier_h"],
        "unsafe_region_fraction": metrics["unsafe_region_fraction"],
        "filter_intervention_fraction": metrics["filter_intervention_fraction"],
        "mean_filter_intervention_normalized": metrics[
            "mean_filter_intervention_normalized"
        ],
        "safety_p99_solve_ms": metrics["safety_p99_solve_ms"],
        "safety_max_solve_ms": metrics["safety_max_solve_ms"],
        "safety_fallback_fraction": metrics["safety_fallback_fraction"],
        "safety_deadline_miss_fraction": metrics[
            "safety_deadline_miss_fraction"
        ],
    }


def _evaluate(
    *,
    seed: int,
    evaluation_set: str,
    safety_enabled: bool,
    duration: float,
    hessian: Optional[np.ndarray] = None,
) -> dict[str, float]:
    if evaluation_set == "hover":
        params, scenario = randomized_tracking_case(seed)
    elif evaluation_set == "obstacle":
        params, scenario = randomized_obstacle_navigation_case(seed)
    else:
        raise ValueError(f"unknown evaluation set {evaluation_set}")
    return analyze_results(
        simulate(
            duration=duration,
            training=False,
            exploration=False,
            safety_enabled=safety_enabled,
            critic_updates_enabled=False,
            seed=seed,
            params=params,
            learning=LearningParams(),
            scenario=scenario,
            initial_critic_hessian=hessian,
        )
    )


def _float(row: dict[str, Any], field: str) -> float:
    return float(row[field])


def assess_gate(
    rows: list[dict[str, Any]],
    training: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    thresholds = config["thresholds"]
    hover_baseline = {
        int(row["evaluation_seed"]): _float(row, "integral_physical_cost")
        for row in rows
        if row["evaluation_set"] == "hover" and row["condition"] == "frozen_lqi"
    }
    collection_effects: list[dict[str, Any]] = []
    all_hover_deltas: list[float] = []
    learned_hover_rows: list[dict[str, Any]] = []
    for collection_id, start in enumerate(config["training_collection_starts"]):
        selected = [
            row
            for row in rows
            if row["evaluation_set"] == "hover"
            and row["condition"] == "fitted_q"
            and int(row["collection_id"]) == collection_id
        ]
        deltas = np.asarray(
            [
                100.0
                * (
                    _float(row, "integral_physical_cost")
                    / hover_baseline[int(row["evaluation_seed"])]
                    - 1.0
                )
                for row in selected
            ]
        )
        learned_hover_rows.extend(selected)
        all_hover_deltas.extend(deltas.tolist())
        collection_effects.append(
            {
                "collection_id": collection_id,
                "training_seed_start": int(start),
                "mean_delta_percent": float(np.mean(deltas)),
                "worst_delta_percent": float(np.max(deltas)),
                "improved_case_count": int(np.sum(deltas < 0.0)),
                "case_count": int(deltas.size),
            }
        )

    filtered = [
        row
        for row in rows
        if row["evaluation_set"] == "obstacle"
        and row["condition"] in {"frozen_lqi_hocbf", "fitted_q_hocbf"}
    ]
    unfiltered_lqi = [
        row
        for row in rows
        if row["evaluation_set"] == "obstacle"
        and row["condition"] == "frozen_lqi"
    ]
    tolerance = float(thresholds["barrier_violation_tolerance"])
    filtered_violations = sum(
        _float(row, "minimum_barrier_h") < tolerance for row in filtered
    )
    fallback_cases = sum(
        _float(row, "safety_fallback_fraction") > 0.0 for row in filtered
    )
    deadline_miss_fraction = float(
        np.mean([_float(row, "safety_deadline_miss_fraction") for row in filtered])
    )
    intervention_case_fraction = float(
        np.mean([_float(row, "filter_intervention_fraction") > 0.0 for row in filtered])
    )
    filtered_goal_fraction = float(
        np.mean([_float(row, "goal_reached_5cm") > 0.5 for row in filtered])
    )
    unfiltered_violation_fraction = float(
        np.mean(
            [_float(row, "minimum_barrier_h") < tolerance for row in unfiltered_lqi]
        )
    )
    accepted_count = sum(bool(item["validation"]["accepted"]) for item in training.values())
    all_hover_delta_array = np.asarray(all_hover_deltas)
    criteria = {
        "all_five_policy_candidates_accepted": accepted_count == 5
        if bool(thresholds["require_all_five_policy_candidates_accepted"])
        else True,
        "at_least_four_collections_improve": sum(
            item["mean_delta_percent"] < 0.0 for item in collection_effects
        )
        >= int(thresholds["minimum_improved_training_collections"]),
        "overall_improvement_is_practical": float(np.mean(all_hover_delta_array))
        <= -float(thresholds["minimum_overall_mean_cost_improvement_percent"]),
        "no_primary_case_catastrophic_regression": float(np.max(all_hover_delta_array))
        <= float(thresholds["maximum_primary_case_cost_regression_percent"]),
        "all_learned_hover_cases_reach_goal": all(
            _float(row, "final_position_error")
            <= float(thresholds["maximum_final_position_error_m"])
            for row in learned_hover_rows
        ),
        "unfiltered_stress_is_active": unfiltered_violation_fraction
        >= float(thresholds["minimum_unfiltered_obstacle_violation_fraction"]),
        "zero_filtered_barrier_violations": filtered_violations
        <= int(thresholds["maximum_filtered_barrier_violations"]),
        "zero_filtered_fallback_cases": fallback_cases
        <= int(thresholds["maximum_filtered_fallback_cases"]),
        "filtered_deadline_is_met": deadline_miss_fraction
        <= float(thresholds["maximum_filtered_deadline_miss_fraction"])
        and max(_float(row, "safety_p99_solve_ms") for row in filtered)
        < float(thresholds["qp_p99_deadline_ms"]),
        "filter_is_active": intervention_case_fraction
        >= float(thresholds["minimum_filtered_intervention_case_fraction"]),
        "all_filtered_cases_reach_goal": filtered_goal_fraction
        >= float(thresholds["minimum_filtered_goal_success_fraction"]),
    }
    return {
        "decision": "pass" if all(criteria.values()) else "fail",
        "criteria": criteria,
        "learning": {
            "collection_effects": collection_effects,
            "overall_mean_delta_percent": float(np.mean(all_hover_delta_array)),
            "worst_case_delta_percent": float(np.max(all_hover_delta_array)),
            "accepted_policy_count": accepted_count,
        },
        "safety": {
            "unfiltered_lqi_violation_fraction": unfiltered_violation_fraction,
            "filtered_barrier_violation_cases": filtered_violations,
            "filtered_fallback_cases": fallback_cases,
            "filtered_deadline_miss_fraction": deadline_miss_fraction,
            "maximum_filtered_case_p99_solve_ms": max(
                _float(row, "safety_p99_solve_ms") for row in filtered
            ),
            "filtered_intervention_case_fraction": intervention_case_fraction,
            "filtered_goal_success_fraction": filtered_goal_fraction,
        },
    }


def run_campaign(config_path: Path, output: Path) -> dict[str, Any]:
    config = load_and_validate_config(config_path)
    summary_path = output / "summary.json"
    if summary_path.exists():
        raise RuntimeError("protected campaign is already complete; refusing to rerun it")
    store = CampaignStore(output, config)
    duration = float(config["evaluation_duration_seconds"])
    hover_seeds = range(
        int(config["hover_evaluation_seeds"]["first"]),
        int(config["hover_evaluation_seeds"]["first"])
        + int(config["hover_evaluation_seeds"]["count"]),
    )
    obstacle_seeds = range(
        int(config["obstacle_evaluation_seeds"]["first"]),
        int(config["obstacle_evaluation_seeds"]["first"])
        + int(config["obstacle_evaluation_seeds"]["count"]),
    )

    for seed in hover_seeds:
        if not store.has_row("hover", seed, "frozen_lqi", -1):
            metrics = _evaluate(
                seed=seed,
                evaluation_set="hover",
                safety_enabled=False,
                duration=duration,
            )
            store.save_row(
                _result_row(
                    collection_id=-1,
                    training_seed_start=-1,
                    evaluation_set="hover",
                    evaluation_seed=seed,
                    condition="frozen_lqi",
                    metrics=metrics,
                )
            )

    for seed in obstacle_seeds:
        for condition, enabled in (
            ("frozen_lqi", False),
            ("frozen_lqi_hocbf", True),
        ):
            if store.has_row("obstacle", seed, condition, -1):
                continue
            metrics = _evaluate(
                seed=seed,
                evaluation_set="obstacle",
                safety_enabled=enabled,
                duration=duration,
            )
            store.save_row(
                _result_row(
                    collection_id=-1,
                    training_seed_start=-1,
                    evaluation_set="obstacle",
                    evaluation_seed=seed,
                    condition=condition,
                    metrics=metrics,
                )
            )

    for collection_id, start in enumerate(config["training_collection_starts"]):
        key = str(collection_id)
        checkpoint = store.checkpoints / f"fitted_q_collection_{collection_id}.npz"
        if key not in store.training or not checkpoint.exists():
            fit, validation = run_fitted_q_development_pilot(
                first_seed=int(start),
                episode_count=int(config["episodes_per_collection"]),
                collection_duration=float(config["collection_duration_seconds"]),
                evaluation_duration=duration,
            )
            with checkpoint.open("wb") as handle:
                np.savez(handle, hessian=validation.hessian)
            store.training[key] = {
                "collection_id": collection_id,
                "training_seed_start": int(start),
                "fit": asdict(fit.diagnostics),
                "validation": asdict(validation),
            }
            store.save_training()
        with np.load(checkpoint) as checkpoint_data:
            hessian = checkpoint_data["hessian"]

        for seed in hover_seeds:
            if store.has_row("hover", seed, "fitted_q", collection_id):
                continue
            metrics = _evaluate(
                seed=seed,
                evaluation_set="hover",
                safety_enabled=False,
                duration=duration,
                hessian=hessian,
            )
            store.save_row(
                _result_row(
                    collection_id=collection_id,
                    training_seed_start=int(start),
                    evaluation_set="hover",
                    evaluation_seed=seed,
                    condition="fitted_q",
                    metrics=metrics,
                )
            )

        for seed in obstacle_seeds:
            for condition, enabled in (("fitted_q", False), ("fitted_q_hocbf", True)):
                if store.has_row("obstacle", seed, condition, collection_id):
                    continue
                metrics = _evaluate(
                    seed=seed,
                    evaluation_set="obstacle",
                    safety_enabled=enabled,
                    duration=duration,
                    hessian=hessian,
                )
                store.save_row(
                    _result_row(
                        collection_id=collection_id,
                        training_seed_start=int(start),
                        evaluation_set="obstacle",
                        evaluation_seed=seed,
                        condition=condition,
                        metrics=metrics,
                    )
                )

    rows = list(store.rows.values())
    assessment = assess_gate(rows, store.training, config)
    package_root = Path(__file__).resolve().parent
    assessment["provenance"] = {
        "config_sha256": _file_sha256(config_path),
        "single_uav_sha256": _file_sha256(package_root / "single_uav.py"),
        "wp1_gate_sha256": _file_sha256(Path(__file__)),
        "case_result_count": len(rows),
    }
    _atomic_json(summary_path, assessment)
    return assessment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/ma_isrl/wp1_single_agent/final_gate.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/ma_isrl/wp1/final_gate"),
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run or resume the protected campaign; otherwise only validate the config",
    )
    args = parser.parse_args()
    config = load_and_validate_config(args.config)
    if not args.execute:
        print(
            "WP1 config valid: "
            f"{len(config['training_collection_starts'])} collections, "
            f"{config['hover_evaluation_seeds']['count']} hover cases, "
            f"{config['obstacle_evaluation_seeds']['count']} obstacle cases."
        )
        return
    summary = run_campaign(args.config, args.output)
    print(json.dumps(summary, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
