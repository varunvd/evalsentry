"""The regression statistics, checked on synthetic data where the answer is known.

Each case is a coin with a true pass probability; a "run" flips it k times. We
then check the method against the truth over many simulated runs: how often it
cries wolf when nothing changed (false alarms), how often it catches a real
drop (power), and how often its interval contains the true change (coverage).
"""

import numpy as np
import pytest

from evalsentry.stats import (
    Estimate,
    classify,
    paired_difference,
    relative_median_change,
    wilson_interval,
)

ROUNDS = 2_000  # enough for the simulations; the tool uses 10,000


def simulate(rng: np.random.Generator, p_base: list[float], p_now: list[float], k: int) -> Estimate:
    base = [rng.binomial(1, p, size=k).astype(float).tolist() for p in p_base]
    now = [rng.binomial(1, p, size=k).astype(float).tolist() for p in p_now]
    return paired_difference(base, now, rounds=ROUNDS, seed=int(rng.integers(1 << 31)))


# Ten cases of mixed difficulty: some always pass, some are genuinely flaky.
P = [1.0, 0.95, 0.9, 0.9, 0.8, 0.8, 0.7, 0.6, 0.5, 0.95]


class TestKnownAnswers:
    def test_identical_runs_have_zero_change(self) -> None:
        scores = [[1.0, 0.0, 1.0], [0.5, 0.5, 0.5]]
        est = paired_difference(scores, scores, rounds=ROUNDS)
        assert est.value == 0.0
        assert est.low <= 0.0 <= est.high

    def test_deterministic_break_is_exact(self) -> None:
        # 3 of 10 cases go from always passing to always failing, with no noise.
        base = [[1.0] * 5 for _ in range(10)]
        now = [[0.0] * 5 if i < 3 else [1.0] * 5 for i in range(10)]
        est = paired_difference(base, now, rounds=ROUNDS)
        assert est == Estimate(-0.3, -0.3, -0.3)
        assert classify(est, 0.05) == "regressed"

    def test_each_case_counts_equally(self) -> None:
        # A case with 10 samples does not outweigh a case with 2.
        base = [[1.0] * 10, [1.0, 1.0]]
        now = [[1.0] * 10, [0.0, 0.0]]
        assert paired_difference(base, now, rounds=ROUNDS).value == pytest.approx(-0.5)

    def test_same_seed_same_answer(self) -> None:
        base = [[1.0, 0, 1, 1, 0], [1.0, 1, 0, 1, 1]]
        now = [[0.0, 0, 1, 1, 0], [1.0, 0, 0, 1, 1]]
        assert paired_difference(base, now, seed=7) == paired_difference(base, now, seed=7)

    def test_rejects_mismatched_input(self) -> None:
        with pytest.raises(ValueError, match="same cases"):
            paired_difference([[1.0, 1.0]], [[1.0, 1.0], [0.0, 0.0]])
        with pytest.raises(ValueError, match="at least 2"):
            paired_difference([[1.0, 1.0], []], [[1.0, 1.0], [0.0, 0.0]])
        with pytest.raises(ValueError, match="no cases"):
            paired_difference([], [])


# Realistic cases for a good prompt: most pass nearly every time.
STABLE = [1.0, 1.0, 0.98, 0.95, 0.95, 0.95, 0.9, 0.9, 0.85, 0.8]


def regressed_share(seed: int, before: list[float], after: list[float], k: int, n: int) -> float:
    rng = np.random.default_rng(seed)
    verdicts = [classify(simulate(rng, before, after, k), 0.05) for _ in range(n)]
    return verdicts.count("regressed") / n


def break_cases(p: list[float], which: tuple[int, ...], to: float = 0.1) -> list[float]:
    return [to if i in which else x for i, x in enumerate(p)]


class TestOnSimulatedRuns:
    def test_false_alarm_rate_when_nothing_changed(self) -> None:
        # Same prompt, same model, re-run: the gate must almost never fire.
        assert regressed_share(1, P, P, k=5, n=300) <= 0.02
        assert regressed_share(11, STABLE, STABLE, k=5, n=300) <= 0.02

    def test_naive_gate_would_fail_on_noise(self) -> None:
        # The motivating problem: "fail if the average dropped at all" fires on
        # roughly half of identical re-runs.
        rng = np.random.default_rng(2)
        drops = [simulate(rng, P, P, k=5).value < 0 for _ in range(300)]
        assert 0.3 < sum(drops) / len(drops) < 0.6

    def test_catches_a_few_broken_cases_in_a_stable_suite(self) -> None:
        # The demo's shape: a good prompt, then three cases break badly.
        # Caught in about 94% of simulated runs at the default 5 samples per case.
        broken = break_cases(STABLE, (2, 3, 9))
        assert regressed_share(3, STABLE, broken, k=5, n=200) >= 0.90

    def test_more_samples_buy_power_on_flaky_cases(self) -> None:
        # On genuinely flaky cases the same breakage is harder to tell from noise;
        # more samples per case is the fix, and the power grows with them.
        broken = break_cases(P, (2, 3, 9))
        power = [regressed_share(4, P, broken, k=k, n=200) for k in (3, 5, 10)]
        assert power[0] < power[1] < power[2]
        assert power[2] >= 0.9

    def test_real_but_tiny_drop_does_not_gate(self) -> None:
        # A 2-point drop is real but below min_effect: it never fails the gate.
        tiny = [p - 0.02 for p in P]
        assert regressed_share(5, P, tiny, k=200, n=50) == 0.0

    def test_one_sample_per_case_is_refused(self) -> None:
        # With one sample, a case's noise is invisible; any verdict would be a guess.
        with pytest.raises(ValueError, match="at least 2"):
            paired_difference([[1.0]], [[0.0]])

    @pytest.mark.parametrize("k", [3, 10])
    def test_interval_covers_the_true_change(self, k: int) -> None:
        rng = np.random.default_rng(7)
        worse = [max(0.0, p - 0.1) for p in P]
        truth = sum(w - p for w, p in zip(worse, P, strict=True)) / len(P)
        hits = 0
        for _ in range(300):
            est = simulate(rng, P, worse, k=k)
            hits += est.low <= truth <= est.high
        # Nominal 95%; the small-sample correction keeps it close even at k=3.
        assert hits / 300 >= 0.90


class TestClassify:
    @pytest.mark.parametrize(
        ("low", "high", "verdict"),
        [
            (-0.30, -0.10, "regressed"),
            (-0.30, -0.04, "inconclusive"),  # surely worse, but maybe not by enough
            (-0.04, 0.04, "unchanged"),
            (-0.10, 0.10, "inconclusive"),
            (0.06, 0.20, "improved"),
        ],
    )
    def test_boundaries(self, low: float, high: float, verdict: str) -> None:
        assert classify(Estimate((low + high) / 2, low, high), 0.05) == verdict


class TestWilson:
    def test_all_passed_is_not_certainty(self) -> None:
        low, high = wilson_interval(5, 5)
        assert low == pytest.approx(0.566, abs=0.001)
        assert high == 1.0

    def test_none_passed(self) -> None:
        low, high = wilson_interval(0, 10)
        assert low == 0.0
        assert high == pytest.approx(0.278, abs=0.001)

    def test_half(self) -> None:
        low, high = wilson_interval(50, 100)
        assert low == pytest.approx(0.404, abs=0.001)
        assert high == pytest.approx(0.596, abs=0.001)

    def test_no_data(self) -> None:
        assert wilson_interval(0, 0) == (0.0, 1.0)


class TestRelativeMedian:
    def test_known_ratio(self) -> None:
        est = relative_median_change([100.0] * 50, [130.0] * 50, rounds=ROUNDS)
        assert est is not None
        assert est.value == pytest.approx(0.30)
        assert est.low == pytest.approx(0.30)

    def test_single_spike_does_not_move_the_median(self) -> None:
        base = [100.0] * 49 + [101.0]
        now = [100.0] * 49 + [10_000.0]
        est = relative_median_change(base, now, rounds=ROUNDS)
        assert est is not None
        assert est.value == pytest.approx(0.0)

    def test_noisy_latency_rise_has_wide_interval(self) -> None:
        rng = np.random.default_rng(8)
        base = rng.lognormal(7.0, 0.5, size=40).tolist()
        now = (rng.lognormal(7.0, 0.5, size=40) * 1.25).tolist()
        est = relative_median_change(base, now, rounds=ROUNDS)
        assert est is not None
        assert est.low < 0.25 < est.high

    def test_empty_or_zero(self) -> None:
        assert relative_median_change([], [1.0]) is None
        assert relative_median_change([0.0, 0.0], [1.0]) is None
