"""The statistics behind "only flag real regressions".

The question evalsentry answers is: *on these test cases, is the new version
worse by more than re-running the old one could explain, and by enough to
matter?* Each case is run several times, so we can see how much its score moves
on its own.

**Stratified bootstrap.** To find how much a suite's average could move by
chance, we re-run the comparison on paper many times (10,000 by default). In
each round, every case's samples are drawn again, with replacement, from that
case's own recorded samples, separately for the baseline and the new run; the
round's result is the average over cases of (new mean − baseline mean). The
middle 95% of those results is the confidence interval for the change. Cases are
never mixed: a case is always compared with itself, so a hard case and an easy
case do not blur each other.

**Two conditions.** A suite has *regressed* only when the whole interval lies
below ``-min_effect``: the drop is larger than the noise (the interval excludes
zero) *and* large enough to matter (by at least ``min_effect``, 5 points by
default). If the interval sits entirely inside ``±min_effect`` the suite is
*unchanged*. If it straddles a boundary, the result is *inconclusive*: the data
cannot tell, and more samples per case would settle it.

The bootstrap uses a fixed seed, so the same results always give the same
verdict; a CI check never flips on a re-run of the comparison itself.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

import numpy as np
from numpy.typing import NDArray

Verdict = Literal["regressed", "improved", "unchanged", "inconclusive"]

MIN_SAMPLES = 2
"""The bootstrap needs two samples of a case to see any noise at all. The config's
``thresholds.min_samples`` (default 3) is the practical floor: simulations in
``tests/test_stats.py`` show intervals that are clearly too narrow below it."""


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a confidence interval."""

    value: float
    low: float
    high: float


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Confidence interval for a pass rate.

    Unlike the textbook ``p ± z·sqrt(p(1-p)/n)``, Wilson's interval behaves at the
    edges: 5 passes out of 5 gives roughly [0.57, 1.0], not [1.0, 1.0].
    """
    if n == 0:
        return 0.0, 1.0
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # At the edges the bound is exact; floating point alone can leave 1e-17 behind.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return low, high


def _resampled_means(
    scores: NDArray[np.float64], rounds: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Means of ``rounds`` resamples (with replacement) of one case's scores.

    Resampling k values understates the spread of their mean by a factor of
    sqrt((k-1)/k): with 5 samples the interval would be about 10% too narrow,
    and with 1 sample it would have no width at all. The deviations are scaled
    back up to correct for that.
    """
    k = len(scores)
    idx = rng.integers(0, k, size=(rounds, k))
    means: NDArray[np.float64] = scores[idx].mean(axis=1)
    if k > 1:
        centre = float(scores.mean())
        means = centre + (means - centre) * math.sqrt(k / (k - 1))
    return means


def paired_difference(
    baseline: Sequence[Sequence[float]],
    current: Sequence[Sequence[float]],
    *,
    confidence: float = 0.95,
    rounds: int = 10_000,
    seed: int = 0,
) -> Estimate:
    """Change in mean score over a set of cases, with a stratified bootstrap interval.

    ``baseline[i]`` and ``current[i]`` are the sample scores of case ``i`` in the
    two runs. Every case must have at least one sample on each side. The point
    estimate is the average over cases of the per-case change in mean score, so
    each case counts equally however many samples it has.
    """
    if len(baseline) != len(current):
        raise ValueError("baseline and current must cover the same cases")
    if not baseline:
        raise ValueError("no cases to compare")
    if any(len(b) < MIN_SAMPLES for b in baseline) or any(len(c) < MIN_SAMPLES for c in current):
        raise ValueError(
            f"every case needs at least {MIN_SAMPLES} scored samples on each side; "
            "with fewer, the run-to-run noise cannot be estimated"
        )

    rng = np.random.default_rng(seed)
    total = np.zeros(rounds)
    point = 0.0
    for b, c in zip(baseline, current, strict=True):
        b_arr = np.asarray(b, dtype=np.float64)
        c_arr = np.asarray(c, dtype=np.float64)
        point += float(c_arr.mean() - b_arr.mean())
        total += _resampled_means(c_arr, rounds, rng) - _resampled_means(b_arr, rounds, rng)
    n = len(baseline)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(total / n, [tail, 100 - tail])
    return Estimate(point / n, float(low), float(high))


def relative_median_change(
    baseline: Sequence[float],
    current: Sequence[float],
    *,
    confidence: float = 0.95,
    rounds: int = 10_000,
    seed: int = 0,
) -> Estimate | None:
    """Relative change in the median (``+0.25`` means 25% higher), with an interval.

    Used for cost and latency, which are skewed and occasionally spike; the
    median ignores a single slow call. Returns None when either side is empty or
    the baseline median is zero.
    """
    if not baseline or not current:
        return None
    b_arr = np.asarray(baseline, dtype=np.float64)
    c_arr = np.asarray(current, dtype=np.float64)
    b_med = float(np.median(b_arr))
    if b_med <= 0:
        return None
    rng = np.random.default_rng(seed)
    b_boot = np.median(b_arr[rng.integers(0, len(b_arr), size=(rounds, len(b_arr)))], axis=1)
    c_boot = np.median(c_arr[rng.integers(0, len(c_arr), size=(rounds, len(c_arr)))], axis=1)
    valid = b_boot > 0
    ratios = c_boot[valid] / b_boot[valid] - 1
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(ratios, [tail, 100 - tail])
    return Estimate(float(np.median(c_arr)) / b_med - 1, float(low), float(high))


def classify(estimate: Estimate, min_effect: float) -> Verdict:
    """Turn a change in score into a verdict (see the module docstring)."""
    if estimate.high < -min_effect:
        return "regressed"
    if estimate.low > min_effect:
        return "improved"
    if estimate.low >= -min_effect and estimate.high <= min_effect:
        return "unchanged"
    return "inconclusive"


@dataclass(frozen=True)
class Confusion:
    """Judge verdicts against human labels, with "pass" as the positive class."""

    both_pass: int
    both_fail: int
    judge_pass_human_fail: int
    judge_fail_human_pass: int

    @property
    def n(self) -> int:
        return (
            self.both_pass
            + self.both_fail
            + self.judge_pass_human_fail
            + self.judge_fail_human_pass
        )

    @property
    def agreement(self) -> float | None:
        return (self.both_pass + self.both_fail) / self.n if self.n else None

    @classmethod
    def of(cls, pairs: Sequence[tuple[bool, bool]]) -> Confusion:
        """``pairs`` are (human_pass, judge_pass)."""
        return cls(
            both_pass=sum(1 for h, j in pairs if h and j),
            both_fail=sum(1 for h, j in pairs if not h and not j),
            judge_pass_human_fail=sum(1 for h, j in pairs if not h and j),
            judge_fail_human_pass=sum(1 for h, j in pairs if h and not j),
        )


def cohen_kappa(c: Confusion) -> float | None:
    """Agreement corrected for chance: 1 is perfect, 0 is what guessing gets.

    Raw agreement flatters a judge when most labels are the same: if 90% of
    answers are good, a judge that always says "pass" agrees 90% of the time and
    has a kappa of 0. Returns None when chance agreement is total (every label
    and every verdict the same), where kappa is undefined.
    """
    n = c.n
    if n == 0:
        return None
    observed = (c.both_pass + c.both_fail) / n
    human_pass = (c.both_pass + c.judge_fail_human_pass) / n
    judge_pass = (c.both_pass + c.judge_pass_human_fail) / n
    expected = human_pass * judge_pass + (1 - human_pass) * (1 - judge_pass)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)
