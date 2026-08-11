"""The two exact bounds must actually cover the quantity they bound.

Both bounds are reported in place of a degenerate percentile bootstrap, and both
are derived rather than named intervals. An external review asked what their
coverage means; until now the repository could not answer, because the existing
tests asserted only that the bounds have the right shape and are non-degenerate.

These tests answer it empirically. For a grid of true paired probabilities they
simulate paired samples, keep the replicates that reproduce the degenerate
observation the bound is written for, and check that the reported interval
contains the true risk difference at least as often as its nominal level.

Coverage is asserted to be *at least* nominal, not equal to it: both bounds take
a worst-case allocation of the unobserved probability mass and are therefore
conservative by construction. A test demanding exact coverage would fail on a
correct bound.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ma_revision.statistics import paired_risk_difference  # noqa: E402

CONFIDENCE = 0.95
PAIRS = 16
REPLICATES = 4000
SEED = 20260806


def _simulate(p10: float, p01: float, pairs: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """One paired sample: each pair is treatment-wins, control-wins, or concordant."""

    draw = rng.random(pairs)
    treatment = np.zeros(pairs, dtype=bool)
    control = np.zeros(pairs, dtype=bool)
    treatment_wins = draw < p10
    control_wins = (draw >= p10) & (draw < p10 + p01)
    concordant = ~(treatment_wins | control_wins)
    treatment[treatment_wins] = True
    control[control_wins] = True
    treatment[concordant] = True
    control[concordant] = True
    return treatment, control


@pytest.mark.parametrize("p10,p01", [(0.02, 0.02), (0.05, 0.03), (0.01, 0.06)])
def test_zero_discordant_bound_covers_the_true_difference(p10: float, p01: float) -> None:
    """Condition on observing no discordant pair, then check coverage."""

    rng = np.random.default_rng(SEED)
    truth = p10 - p01
    covered = 0
    kept = 0
    for _ in range(REPLICATES):
        treatment, control = _simulate(p10, p01, PAIRS, rng)
        if np.any(treatment != control):
            continue
        kept += 1
        effect = paired_risk_difference(treatment, control, confidence=CONFIDENCE)
        assert effect["method"] == "exact_zero_discordant_bound"
        if effect["ci_lower"] <= truth <= effect["ci_upper"]:
            covered += 1

    assert kept >= 30, f"only {kept} degenerate replicates; raise REPLICATES"
    assert covered / kept >= CONFIDENCE, (
        f"coverage {covered / kept:.3f} below nominal {CONFIDENCE} over {kept} "
        "conditioned replicates"
    )


@pytest.mark.parametrize("p10,p01", [(0.97, 0.02), (0.94, 0.05), (0.90, 0.08)])
def test_all_discordant_bound_covers_the_true_difference(p10: float, p01: float) -> None:
    """Condition on every pair being discordant one way, then check coverage."""

    rng = np.random.default_rng(SEED + 1)
    truth = p10 - p01
    covered = 0
    kept = 0
    for _ in range(REPLICATES):
        treatment, control = _simulate(p10, p01, PAIRS, rng)
        if not (np.all(treatment != control) and len(np.unique(treatment)) == 1):
            continue
        kept += 1
        effect = paired_risk_difference(treatment, control, confidence=CONFIDENCE)
        assert effect["method"] == "exact_all_discordant_bound"
        if effect["ci_lower"] <= truth <= effect["ci_upper"]:
            covered += 1

    assert kept >= 30, f"only {kept} degenerate replicates; raise REPLICATES"
    assert covered / kept >= CONFIDENCE, (
        f"coverage {covered / kept:.3f} below nominal {CONFIDENCE} over {kept} "
        "conditioned replicates"
    )


def test_the_bounds_match_their_published_formulas() -> None:
    """Guard the closed forms the supplement derives.

    If either formula is edited, the supplement's derivation and the code stop
    agreeing, and this fails rather than the discrepancy shipping.
    """

    alpha = 1.0 - CONFIDENCE
    slack = 1.0 - alpha ** (1.0 / PAIRS)

    agreeing = np.ones(PAIRS, dtype=bool)
    zero = paired_risk_difference(agreeing, agreeing, confidence=CONFIDENCE)
    assert zero["ci_upper"] == pytest.approx(slack)
    assert zero["ci_lower"] == pytest.approx(-slack)

    treatment = np.ones(PAIRS, dtype=bool)
    control = np.zeros(PAIRS, dtype=bool)
    every = paired_risk_difference(treatment, control, confidence=CONFIDENCE)
    assert every["risk_difference"] == pytest.approx(1.0)
    assert every["ci_lower"] == pytest.approx(1.0 - 2.0 * slack)
    assert every["ci_upper"] == pytest.approx(1.0)
