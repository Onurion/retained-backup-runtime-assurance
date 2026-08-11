"""Case-level statistics for the revision.

The report's statistical criticism is that consecutive control samples inside a
trajectory are not independent Bernoulli trials, so a sample-level zero-event
interval overstates what the evidence supports.  Everything here therefore
treats the **case** as the experimental unit and reports control-sample counts
only as exposure.

Deterministic by construction: every bootstrap draws from a seeded
``numpy.random.default_rng``, so re-running the analysis reproduces the numbers
exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isnan
from typing import Iterable, Sequence

import numpy as np


DEFAULT_BOOTSTRAP_RESAMPLES = 10000
DEFAULT_BOOTSTRAP_SEED = 20260804
DEFAULT_CONFIDENCE = 0.95


# --------------------------------------------------------------------------
# Binomial intervals
# --------------------------------------------------------------------------


def clopper_pearson(successes: int, trials: int, confidence: float = DEFAULT_CONFIDENCE) -> tuple[float, float]:
    """Exact binomial interval; correct at 0 and at ``trials`` successes."""

    from scipy.stats import beta  # local import keeps import cost off the hot path

    if trials <= 0:
        return (float("nan"), float("nan"))
    alpha = 1.0 - confidence
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2.0, successes, trials - successes + 1))
    upper = (
        1.0
        if successes == trials
        else float(beta.ppf(1.0 - alpha / 2.0, successes + 1, trials - successes))
    )
    return (lower, upper)


@dataclass(frozen=True)
class ProportionResult:
    successes: int
    trials: int
    proportion: float
    lower: float
    upper: float
    exposure_control_samples: int

    def as_dict(self) -> dict:
        return {
            "successes": self.successes,
            "cases": self.trials,
            "proportion": self.proportion,
            "ci_lower": self.lower,
            "ci_upper": self.upper,
            "confidence": DEFAULT_CONFIDENCE,
            "interval": "exact_clopper_pearson",
            "experimental_unit": "case",
            "exposure_control_samples": self.exposure_control_samples,
            "exposure_note": (
                "Control samples are reported as exposure only. Consecutive "
                "samples within a trajectory are dependent and are not treated "
                "as independent Bernoulli trials."
            ),
        }


def case_proportion(
    outcomes: Sequence[bool],
    *,
    exposure_control_samples: int = 0,
    confidence: float = DEFAULT_CONFIDENCE,
) -> ProportionResult:
    trials = len(outcomes)
    successes = int(sum(1 for item in outcomes if item))
    lower, upper = clopper_pearson(successes, trials, confidence)
    return ProportionResult(
        successes=successes,
        trials=trials,
        proportion=(successes / trials) if trials else float("nan"),
        lower=lower,
        upper=upper,
        exposure_control_samples=int(exposure_control_samples),
    )


# --------------------------------------------------------------------------
# Paired case-level effects
# --------------------------------------------------------------------------


def _percentile_interval(samples: np.ndarray, confidence: float) -> tuple[float, float]:
    alpha = 1.0 - confidence
    return (
        float(np.percentile(samples, 100.0 * alpha / 2.0)),
        float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0))),
    )


def paired_risk_difference(
    treatment: Sequence[bool],
    control: Sequence[bool],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict:
    """Paired binary effect over genuinely paired cases."""

    if len(treatment) != len(control):
        raise ValueError("paired comparison requires equal-length case vectors")
    first = np.asarray(treatment, dtype=float)
    second = np.asarray(control, dtype=float)
    pairs = first.size
    if pairs == 0:
        return {"pairs": 0, "risk_difference": float("nan")}
    difference = float(np.mean(first) - np.mean(second))
    discordant = int(np.count_nonzero(first != second))

    if discordant == 0:
        # Every pair agrees, so every bootstrap resample reproduces a difference
        # of exactly zero and the percentile interval collapses to [0, 0]. That
        # is an artefact of resampling a degenerate sample, not a statement that
        # the population risk difference is known to be zero. Report instead the
        # exact bound implied by observing no discordant pair in ``pairs`` trials:
        # if the discordance probability were larger than ``1 - alpha**(1/n)``,
        # seeing zero discordant pairs would have probability below ``alpha``.
        alpha = 1.0 - confidence
        bound = float(1.0 - alpha ** (1.0 / pairs))
        return {
            "pairs": int(pairs),
            "treatment_successes": int(first.sum()),
            "control_successes": int(second.sum()),
            "discordant_pairs": 0,
            "risk_difference": difference,
            "ci_lower": -bound,
            "ci_upper": bound,
            "confidence": confidence,
            "method": "exact_zero_discordant_bound",
            "interpretation": (
                "No pair disagreed, so the observed risk difference is exactly "
                "zero and a bootstrap interval would be degenerate. The reported "
                "interval is the exact bound implied by zero discordant pairs in "
                f"{pairs} trials; it is not evidence that the two arms are "
                "identical, only that any difference is smaller than the bound."
            ),
        }

    if discordant == pairs and np.all(first != second) and len(np.unique(first)) == 1:
        # The mirror-image degeneracy: *every* pair disagrees, and all in the
        # same direction, so the observed difference is exactly +/-1 and every
        # resample reproduces it. The percentile interval collapses to a point
        # for the same reason as above and must not be printed as one.
        #
        # The bound comes from the same device: if the probability of a pair
        # that is not of the observed kind exceeded ``1 - alpha**(1/n)``, then
        # seeing none of them in ``n`` trials would have probability below
        # ``alpha``. Each such pair can move the difference by at most two
        # (from a win to a loss), which gives the conservative bound below.
        alpha = 1.0 - confidence
        slack = float(1.0 - alpha ** (1.0 / pairs))
        sign = 1.0 if difference > 0 else -1.0
        bounded = sign * (1.0 - 2.0 * slack)
        return {
            "pairs": int(pairs),
            "treatment_successes": int(first.sum()),
            "control_successes": int(second.sum()),
            "discordant_pairs": int(discordant),
            "risk_difference": difference,
            "ci_lower": min(bounded, difference),
            "ci_upper": max(bounded, difference),
            "confidence": confidence,
            "method": "exact_all_discordant_bound",
            "interpretation": (
                f"All {pairs} pairs disagreed in the same direction, so the "
                "observed difference is exactly "
                f"{difference:+.0f} and a bootstrap interval would be "
                "degenerate. The reported bound is the exact one implied by "
                f"observing no pair of the other kind in {pairs} trials."
            ),
        }

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, pairs, size=(resamples, pairs))
    draws = first[indices].mean(axis=1) - second[indices].mean(axis=1)
    lower, upper = _percentile_interval(draws, confidence)
    return {
        "pairs": int(pairs),
        "treatment_successes": int(first.sum()),
        "control_successes": int(second.sum()),
        "discordant_pairs": discordant,
        "risk_difference": difference,
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence": confidence,
        "method": "paired_percentile_bootstrap",
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
    }


def clustered_paired_risk_difference(
    treatment: Sequence[bool],
    control: Sequence[bool],
    clusters: Sequence[str],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict:
    """Paired binary effect when rows share a base scenario.

    Running one scenario at four fault rates yields four rows, but not four
    independent observations: a scenario whose geometry makes replanning hard is
    hard at every rate. Resampling rows would treat that shared difficulty as
    four separate pieces of evidence and return an interval too narrow to be
    honest.

    This resamples whole clusters instead, so a scenario enters or leaves the
    resample as a unit and the interval reflects how many *independent*
    scenarios there really are. The point estimate is unchanged: clustering
    changes what the interval means, not the effect.

    The interval usually widens, but it is not guaranteed to. When every cluster
    behaves alike, between-cluster variance is small and the clustered interval
    can be narrower than the row-level one. That is not a reason to prefer the
    row-level interval -- it was answering the wrong question either way.
    """

    if not (len(treatment) == len(control) == len(clusters)):
        raise ValueError("clustered comparison requires equal-length vectors")
    first = np.asarray(treatment, dtype=float)
    second = np.asarray(control, dtype=float)
    rows = first.size
    if rows == 0:
        return {"rows": 0, "clusters": 0, "risk_difference": float("nan")}

    labels = list(dict.fromkeys(str(name) for name in clusters))
    index = {name: position for position, name in enumerate(labels)}
    membership = [np.flatnonzero(np.asarray([index[str(name)] for name in clusters]) == position)
                  for position in range(len(labels))]
    difference = float(np.mean(first) - np.mean(second))
    discordant = int(np.count_nonzero(first != second))
    discordant_clusters = int(sum(
        1 for members in membership
        if np.any(first[members] != second[members])
    ))

    if discordant == 0:
        # No pair disagreed anywhere, so the bootstrap is degenerate for the
        # same reason as in the unclustered case -- but the exact bound must be
        # computed on the number of independent clusters, not the number of
        # rows, or it would inherit exactly the overstatement clustering exists
        # to remove.
        alpha = 1.0 - confidence
        bound = float(1.0 - alpha ** (1.0 / len(labels)))
        return {
            "rows": int(rows),
            "clusters": len(labels),
            "discordant_pairs": 0,
            "discordant_clusters": 0,
            "risk_difference": difference,
            "ci_lower": -bound,
            "ci_upper": bound,
            "confidence": confidence,
            "method": "exact_zero_discordant_bound_clustered",
            "interpretation": (
                "No pair disagreed, so the observed difference is exactly zero "
                "and a bootstrap would be degenerate. The bound is the exact one "
                f"implied by zero discordant clusters in {len(labels)} of them."
            ),
        }

    rng = np.random.default_rng(seed)
    draws = np.empty(resamples, dtype=float)
    for draw in range(resamples):
        chosen = rng.integers(0, len(labels), size=len(labels))
        picked = np.concatenate([membership[position] for position in chosen])
        draws[draw] = float(np.mean(first[picked]) - np.mean(second[picked]))
    lower, upper = _percentile_interval(draws, confidence)
    return {
        "rows": int(rows),
        "clusters": len(labels),
        "rows_per_cluster": sorted({int(members.size) for members in membership}),
        "treatment_successes": int(first.sum()),
        "control_successes": int(second.sum()),
        "discordant_pairs": discordant,
        "discordant_clusters": discordant_clusters,
        "risk_difference": difference,
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence": confidence,
        "method": "clustered_paired_percentile_bootstrap",
        "cluster_unit": "base scenario",
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
    }


def paired_continuous_effect(
    treatment: Sequence[float],
    control: Sequence[float],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> dict:
    """Median paired difference, a matched-pair rank test, and effect sizes.

    Reports the effect and its interval alongside the p-value, and never uses a
    large case count to imply practical importance.
    """

    first = np.asarray(treatment, dtype=float)
    second = np.asarray(control, dtype=float)
    if first.shape != second.shape:
        raise ValueError("paired comparison requires equal-length case vectors")
    finite = np.isfinite(first) & np.isfinite(second)
    first, second = first[finite], second[finite]
    pairs = first.size
    if pairs == 0:
        return {"pairs": 0, "median_paired_difference": float("nan")}
    difference = first - second

    if np.all(difference == difference[0]):
        # Every pair differs by the same amount, so every bootstrap resample
        # reproduces that value and the percentile interval collapses to a
        # point. That is an artefact of resampling a degenerate sample, not a
        # statement that the effect is known exactly. The commonest case is two
        # arms proved to execute identically, where the honest report is exact
        # equality rather than an interval.
        constant = float(difference[0])
        return {
            # The full contract is returned so that consumers formatting a
            # normal result do not need a special case; only the interval is
            # withheld, because only the interval is inestimable.
            "pairs": int(pairs),
            "treatment_median": float(np.median(first)),
            "control_median": float(np.median(second)),
            "median_paired_difference": constant,
            "mean_paired_difference": constant,
            "ci_lower": None,
            "ci_upper": None,
            "confidence": confidence,
            "improved_pairs": int(pairs) if constant < 0.0 else 0,
            "worsened_pairs": int(pairs) if constant > 0.0 else 0,
            "method": "degenerate_constant_difference",
            "interpretation_note": (
                "A small p-value with many paired cases does not establish "
                "practical or general algorithmic superiority. Read the effect "
                "size, the interval and the implementation conditions together."
            ),
            "interpretation": (
                f"All {pairs} pairs differ by exactly {constant:g}, so no "
                "interval is estimable and none is reported. "
                + (
                    "The two arms are identical on this measure."
                    if constant == 0.0
                    else "The difference is exact rather than estimated."
                )
            ),
        }

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, pairs, size=(resamples, pairs))
    draws = np.median(difference[indices], axis=1)
    lower, upper = _percentile_interval(draws, confidence)

    result = {
        "pairs": int(pairs),
        "treatment_median": float(np.median(first)),
        "control_median": float(np.median(second)),
        "median_paired_difference": float(np.median(difference)),
        "mean_paired_difference": float(np.mean(difference)),
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence": confidence,
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
        "improved_pairs": int(np.count_nonzero(difference < 0.0)),
        "worsened_pairs": int(np.count_nonzero(difference > 0.0)),
        "tied_pairs": int(np.count_nonzero(difference == 0.0)),
    }
    spread = float(np.std(difference, ddof=1)) if pairs > 1 else float("nan")
    result["standardised_mean_difference"] = (
        float(np.mean(difference) / spread) if spread and not isnan(spread) and spread > 0 else float("nan")
    )
    nonzero = difference[difference != 0.0]
    if nonzero.size >= 1:
        result["matched_pair_win_fraction"] = float(
            np.count_nonzero(nonzero < 0.0) / nonzero.size
        )
        try:
            from scipy.stats import wilcoxon

            statistic, pvalue = wilcoxon(first, second, zero_method="wilcox")
            result["wilcoxon_statistic"] = float(statistic)
            result["wilcoxon_p"] = float(pvalue)
        except Exception as error:  # pragma: no cover - degenerate inputs
            result["wilcoxon_error"] = f"{type(error).__name__}: {error}"
    result["interpretation_note"] = (
        "A small p-value with many paired cases does not establish practical or "
        "general algorithmic superiority. Read the effect size, the interval and "
        "the implementation conditions together."
    )
    return result


def holm_adjust(pvalues: Iterable[tuple[str, float]]) -> dict[str, float]:
    """Holm step-down familywise adjustment over named p-values."""

    items = [(name, float(value)) for name, value in pvalues if np.isfinite(value)]
    items.sort(key=lambda pair: pair[1])
    count = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for index, (name, value) in enumerate(items):
        candidate = min(1.0, (count - index) * value)
        running = max(running, candidate)
        adjusted[name] = running
    return adjusted


def describe(values: Sequence[float]) -> dict:
    """Distribution summary with tails, for timing and work quantities."""

    array = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if array.size == 0:
        return {"count": 0}
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75.0)),
        "p95": float(np.percentile(array, 95.0)),
        "p99": float(np.percentile(array, 99.0)),
        "max": float(np.max(array)),
        "min": float(np.min(array)),
    }


__all__ = [
    "DEFAULT_BOOTSTRAP_RESAMPLES",
    "DEFAULT_BOOTSTRAP_SEED",
    "DEFAULT_CONFIDENCE",
    "ProportionResult",
    "case_proportion",
    "clopper_pearson",
    "clustered_paired_risk_difference",
    "describe",
    "holm_adjust",
    "paired_continuous_effect",
    "paired_risk_difference",
]
