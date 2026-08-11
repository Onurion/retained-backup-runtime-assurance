"""The retention experiment must isolate one thing, and report honestly.

This is the only comparison in the paper that can separate retention from
scheduling, so two properties carry it: the arms must differ in exactly one
declared respect, and the fault schedule must be identical in both. If either
fails, the headline effect is not attributable to retention.

A third property is tested because the executed campaign violated a
pre-registered expectation: the analysis must surface that violation rather than
absorb it, and must not attribute intrinsic replanning infeasibility to injected
faults.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from ma_revision.provenance import SEED_DOMAINS
from ma_revision.retention import (
    ARMS,
    FAULT_KINDS,
    RETENTION_OUTCOMES,
    FaultSchedule,
    arm_is_matched,
    classify,
)

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "experiments/ablations/retention_faults_v1"


def _runner():
    spec = importlib.util.spec_from_file_location(
        "_run_retention", ROOT / "run_retention_faults.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# The arms differ in exactly one thing
# --------------------------------------------------------------------------


def test_arms_differ_only_in_whether_the_suffix_is_carried() -> None:
    assert arm_is_matched("retained", "solve_dependent")


def test_the_retained_arm_carries_the_suffix_and_the_other_does_not() -> None:
    assert ARMS["retained"]["carries_suffix"] is True
    assert ARMS["solve_dependent"]["carries_suffix"] is False


def test_there_are_exactly_two_arms() -> None:
    """A third arm would reintroduce the confound this experiment removes."""

    assert set(ARMS) == {"retained", "solve_dependent"}


# --------------------------------------------------------------------------
# The disturbance is identical and clock-free
# --------------------------------------------------------------------------


def test_the_schedule_is_deterministic_in_the_seed() -> None:
    a = FaultSchedule.build(seed=4242, horizon=300, replanning_period=25, fault_rate=0.5)
    b = FaultSchedule.build(seed=4242, horizon=300, replanning_period=25, fault_rate=0.5)
    assert a.kinds == b.kinds


def test_different_seeds_give_different_schedules() -> None:
    a = FaultSchedule.build(seed=1, horizon=300, replanning_period=25, fault_rate=0.5)
    b = FaultSchedule.build(seed=2, horizon=300, replanning_period=25, fault_rate=0.5)
    assert a.kinds != b.kinds


def test_a_zero_rate_injects_nothing() -> None:
    schedule = FaultSchedule.build(
        seed=7, horizon=300, replanning_period=25, fault_rate=0.0
    )
    assert schedule.fault_count == 0
    assert set(schedule.kinds) == {"none"}


def test_a_unit_rate_injects_at_every_point() -> None:
    schedule = FaultSchedule.build(
        seed=7, horizon=300, replanning_period=25, fault_rate=1.0
    )
    assert schedule.fault_count == len(schedule.kinds)
    assert "none" not in schedule.kinds


def test_every_injected_kind_is_declared() -> None:
    schedule = FaultSchedule.build(
        seed=11, horizon=600, replanning_period=25, fault_rate=1.0
    )
    assert set(schedule.kinds) <= set(FAULT_KINDS)


def test_schedules_are_nested_across_fault_rates() -> None:
    """Raising the rate must add faults without relocating existing ones.

    Without this, the monotone trend across rates would confound how often the
    planner fails with where in the mission it fails, and the ladder could not
    be read as a dose response.
    """

    rates = (0.0, 0.25, 0.5, 1.0)
    schedules = [
        FaultSchedule.build(
            seed=11, horizon=600, replanning_period=25, fault_rate=rate
        )
        for rate in rates
    ]
    faulty = [
        {index for index, kind in enumerate(schedule.kinds) if kind != "none"}
        for schedule in schedules
    ]
    for lower, higher in zip(faulty, faulty[1:]):
        assert lower <= higher


def test_there_is_exactly_one_injected_fault_kind() -> None:
    """The taxonomy must not describe a distinction the code does not make."""

    schedule = FaultSchedule.build(
        seed=11, horizon=600, replanning_period=25, fault_rate=1.0
    )
    assert set(schedule.kinds) == {"attempt_unavailable"}
    assert set(FAULT_KINDS) == {"none", "attempt_unavailable"}


def test_faults_fall_only_on_replanning_points() -> None:
    schedule = FaultSchedule.build(
        seed=3, horizon=300, replanning_period=25, fault_rate=1.0
    )
    assert schedule.at(0) is None
    assert schedule.at(24) is None
    assert schedule.at(25) is not None
    assert schedule.at(26) is None
    assert schedule.at(50) is not None


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------


def test_a_lost_command_is_not_reported_as_completion() -> None:
    assert classify({"plan_valid": True, "lost_command_step": 25}) == (
        "lost_certified_command"
    )
    assert classify({"plan_valid": True, "lost_command_step": None}) == "completed"
    assert classify({"plan_valid": False}) == "plan_unavailable"


def test_every_classification_is_declared() -> None:
    produced = {
        classify({"plan_valid": False}),
        classify({"plan_valid": True, "lost_command_step": 3}),
        classify({"plan_valid": True, "lost_command_step": None}),
    }
    assert produced <= set(RETENTION_OUTCOMES)


# --------------------------------------------------------------------------
# Design
# --------------------------------------------------------------------------


def test_runner_seeds_stay_in_their_declared_domain() -> None:
    module = _runner()
    domain = SEED_DOMAINS["ablations"]
    protected = SEED_DOMAINS["protected"]
    for spec in module.cases():
        assert domain.contains_scenario(spec.scenario_seed)
        assert domain.contains_noise(spec.noise_seed)
        assert not protected.contains_scenario(spec.scenario_seed)


def test_the_rate_sweep_includes_a_zero_control() -> None:
    module = _runner()
    assert module.FAULT_RATES[0] == 0.0
    assert list(module.FAULT_RATES) == sorted(module.FAULT_RATES)


def test_the_runner_declares_what_a_lost_command_means() -> None:
    module = _runner()
    rules = " ".join(module.validate()["interpretation_rules"]).lower()
    assert "not a collision" in rules
    assert "replayed identically" in rules or "replayed" in rules


# --------------------------------------------------------------------------
# Executed campaign
# --------------------------------------------------------------------------


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="retention campaign not analysed"
)
def test_recorded_analysis_reports_the_control_violation() -> None:
    """The pre-registered control failed; the analysis must say so."""

    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    if analysis["control_condition_holds"]:
        pytest.skip("control held; nothing to disclose")
    assert "did not hold" in analysis["control_note"]
    assert analysis["intrinsic_infeasibility"]["cases"], (
        "a control violation is reported without naming the affected cases"
    )


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="retention campaign not analysed"
)
def test_intrinsic_losses_are_not_attributed_to_injected_faults() -> None:
    """Conflating the two would inflate the reported effect."""

    summary = json.loads((CAMPAIGN / "summary.json").read_text(encoding="utf-8"))
    for row in summary["rows"]:
        if not row.get("plan_valid") or row.get("lost_command_step") is None:
            continue
        injected = row["schedule"]["faults"]
        if injected == 0:
            # a loss with no injected fault must be intrinsic, and the run must
            # not claim to have absorbed anything
            assert row["faults_absorbed"] == 0


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="retention campaign not analysed"
)
def test_the_retained_arm_never_loses_a_certified_command() -> None:
    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    for rate, cell in analysis["table"].items():
        retained = cell["retained"]
        assert retained["completed"] == retained["executed"], (
            f"the retained arm lost a certified command at rate {rate}"
        )


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="retention campaign not analysed"
)
def test_the_pooled_effect_uses_the_scenario_as_the_experimental_unit() -> None:
    """The rows are clustered, and the reported interval must say so.

    Each base scenario contributes one row per fault rate. An interval that
    resamples rows treats one scenario's difficulty as several independent
    observations; that is what the earlier analysis did, and this test is here
    so it cannot happen silently again.
    """

    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    effect = analysis["clustered_completion_difference"]
    rates = analysis["table"]
    executed = sum(cell["retained"]["executed"] for cell in rates.values())

    assert effect["rows"] == executed
    assert effect["clusters"] == executed // len(rates)
    assert effect["clusters"] < effect["rows"], (
        "clustering is pointless if every cluster holds one row"
    )
    assert effect["cluster_unit"] == "base scenario"


def test_per_rate_effects_are_reported_and_need_no_clustering() -> None:
    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    by_rate = analysis["completion_difference_by_rate"]
    assert set(by_rate) == set(analysis["table"])
    for name, effect in by_rate.items():
        assert effect["pairs"] == analysis["table"][name]["retained"]["executed"]


def test_no_reported_interval_has_zero_width() -> None:
    """Every degenerate case must be routed to an exact bound instead."""

    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    effects = [analysis["clustered_completion_difference"]]
    effects += list(analysis["completion_difference_by_rate"].values())
    for effect in effects:
        lower, upper = effect.get("ci_lower"), effect.get("ci_upper")
        if lower is None or upper is None:
            continue
        assert lower != upper, f"zero-width interval from {effect['method']}"
