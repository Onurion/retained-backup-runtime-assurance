"""Pre-takeoff admission must be measured, classified and reported honestly.

Two failure modes are guarded here. First, a rejection whose message matches no
declared gate must land in an explicit unclassified bucket rather than being
absorbed into a neighbouring category -- the first execution of this campaign
found a gate that had not been enumerated, and it was the bucket that surfaced
it. Second, a route contract that could never be generated must not be counted
as an admission failure, because that would charge a route-planning limitation
to the certificate.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from ma_revision.initial_admission import (
    ADMISSION_GATES,
    NOT_OFFERED,
    PROBE_DURATION_SECONDS,
    UNCLASSIFIED,
    admission_outcome,
    classify_rejection,
    declared_gates,
    gate_documentation,
    is_admission_failure,
)
from ma_revision.provenance import SEED_DOMAINS

ROOT = Path(__file__).resolve().parents[1]
MULTI_UAV = ROOT / "src/ma_isrl/multi_uav.py"
CAMPAIGN = ROOT / "experiments/sensitivity/initial_admission_v1"


def _runner():
    spec = importlib.util.spec_from_file_location(
        "_run_initial_admission", ROOT / "run_initial_admission.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# The declared gates are real
# --------------------------------------------------------------------------


def test_every_declared_gate_message_exists_in_the_simulator() -> None:
    source = MULTI_UAV.read_text(encoding="utf-8")
    for gate, entry in ADMISSION_GATES.items():
        assert entry["match"] in source, f"{gate} matches no message in the simulator"


def test_every_declared_gate_names_its_source_line() -> None:
    lines = MULTI_UAV.read_text(encoding="utf-8").splitlines()
    for gate, entry in ADMISSION_GATES.items():
        number = int(entry["source"].split(":")[1])
        window = "\n".join(lines[number - 3 : number + 3])
        assert entry["match"] in window, (
            f"{gate} claims {entry['source']} but that neighbourhood does not "
            "contain its message"
        )


def test_no_raise_site_is_left_undeclared() -> None:
    """Every admission-time raise in the simulator must map to a declared gate."""

    source = MULTI_UAV.read_text(encoding="utf-8")
    declared = [entry["match"] for entry in ADMISSION_GATES.values()]
    for line in source.splitlines():
        stripped = line.strip().strip('"')
        if stripped.startswith("initial ") and stripped.endswith(": "):
            assert any(match in stripped for match in declared), (
                f"undeclared admission message: {stripped!r}"
            )


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------


def test_each_gate_classifies_to_itself() -> None:
    for gate, entry in ADMISSION_GATES.items():
        assert classify_rejection(f"ValueError: {entry['match']} (detail)") == gate


def test_an_unknown_rejection_is_not_absorbed_into_a_known_gate() -> None:
    assert classify_rejection("ValueError: something nobody enumerated") == UNCLASSIFIED


def test_the_terminal_set_gate_is_recognised_despite_its_exception_type() -> None:
    """It raises ValueError, not RobustAdmissionError; matching on type would miss it."""

    message = "ValueError: goal hover terminal set is not admissible: agent 0"
    assert "RobustAdmissionError" not in message
    assert is_admission_failure(message)
    assert classify_rejection(message) == "terminal_set_inadmissible"


def test_a_missing_contract_is_not_an_admission_failure() -> None:
    row = {"contract_generated": False, "exception": None}
    assert admission_outcome(row) == NOT_OFFERED
    assert NOT_OFFERED not in declared_gates()


def test_a_clean_run_is_admitted() -> None:
    assert admission_outcome({"contract_generated": True, "exception": None}) == (
        "admitted"
    )


def test_a_non_admission_exception_is_not_silently_admitted() -> None:
    row = {"contract_generated": True, "exception": "RuntimeError: unrelated"}
    assert admission_outcome(row) == UNCLASSIFIED


def test_the_gate_documentation_states_the_fail_closed_property() -> None:
    text = gate_documentation()
    assert "before any command is applied" in text
    assert "no trajectory rather than an uncertified one" in text
    for gate in ADMISSION_GATES:
        assert gate in text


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


def test_the_probe_is_short_enough_not_to_measure_the_mission() -> None:
    module = _runner()
    assert PROBE_DURATION_SECONDS <= 0.1
    for spec in module.cases():
        assert spec.duration_seconds == PROBE_DURATION_SECONDS


def test_the_ladder_starts_at_the_deployed_bound():
    module = _runner()
    assert module.SCALES[0] == 1.0
    assert list(module.SCALES) == sorted(module.SCALES)
    assert list(module.REFINEMENT_SCALES) == sorted(module.REFINEMENT_SCALES)


def test_the_refinement_is_a_separate_campaign() -> None:
    """Pooling it with the pre-registered ladder would inflate a denominator."""

    module = _runner()
    assert module.REFINEMENT_CAMPAIGN != module.CAMPAIGN


def test_runner_declares_the_denominator_policy() -> None:
    module = _runner()
    validation = module.validate()
    assert "not as an admission failure" in validation["denominator_policy"]
    assert any("fail-closed" in rule for rule in validation["interpretation_rules"])
    assert any("unexercised gate" in rule for rule in validation["interpretation_rules"])


# --------------------------------------------------------------------------
# Executed campaign
# --------------------------------------------------------------------------


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="admission campaign not analysed"
)
def test_recorded_analysis_classifies_every_row() -> None:
    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    assert UNCLASSIFIED not in analysis["gates_observed"], (
        "an observed rejection matched no declared gate; declare it rather than "
        "leaving it unclassified"
    )
    for stage in analysis["stages"].values():
        for entry in stage.values():
            assert entry["offered"] + entry["not_offered"] == entry["attempted"]
            assert entry["admitted"] <= entry["offered"]
            assert sum(entry["gates"].values()) == entry["offered"] - entry["admitted"]


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="admission campaign not analysed"
)
def test_the_two_ladders_are_reported_separately() -> None:
    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    assert len(analysis["stages"]) == 2
    assert "never pooled" in analysis["pooling_policy"]


@pytest.mark.skipif(
    not (CAMPAIGN / "analysis.json").is_file(), reason="admission campaign not analysed"
)
def test_admission_succeeds_at_the_deployed_bound() -> None:
    analysis = json.loads((CAMPAIGN / "analysis.json").read_text(encoding="utf-8"))
    deployed = analysis["deployed_admission"]
    assert deployed["successes"] == deployed["cases"] > 0
