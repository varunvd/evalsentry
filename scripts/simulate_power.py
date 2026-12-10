"""How often does the gate fire? Measured on simulated suites where the truth is known.

Each case is a coin with a true pass probability; a run flips it k times. For
every scenario we simulate many baseline/current pairs and count how often the
verdict is "regressed", next to a naive gate that fails on any drop in the
average. Prints a Markdown table (used in the README).

    uv run python scripts/simulate_power.py
"""

from __future__ import annotations

import numpy as np

from evalsentry.stats import classify, paired_difference

MIN_EFFECT = 0.05
TRIALS = 400
ROUNDS = 2_000
SAMPLES = (3, 5, 10)

# Ten cases from a good prompt: most pass nearly every time.
STABLE = [1.0, 1.0, 0.98, 0.95, 0.95, 0.95, 0.9, 0.9, 0.85, 0.8]
# Ten cases of mixed difficulty: some genuinely flaky.
FLAKY = [1.0, 0.95, 0.9, 0.9, 0.8, 0.8, 0.7, 0.6, 0.5, 0.95]


def broken(p: list[float], which: tuple[int, ...], to: float = 0.1) -> list[float]:
    return [to if i in which else x for i, x in enumerate(p)]


SCENARIOS: list[tuple[str, list[float], list[float]]] = [
    ("Nothing changed (stable suite)", STABLE, STABLE),
    ("Nothing changed (flaky suite)", FLAKY, FLAKY),
    ("3 of 10 cases break (stable suite)", STABLE, broken(STABLE, (2, 3, 9))),
    ("3 of 10 cases break (flaky suite)", FLAKY, broken(FLAKY, (2, 3, 9))),
    ("Every case 3 points worse (real, but small)", FLAKY, [p - 0.03 for p in FLAKY]),
]


def run(before: list[float], after: list[float], k: int, seed: int) -> tuple[float, float]:
    """Share of trials where (evalsentry, naive gate) would fail the check."""
    rng = np.random.default_rng(seed)
    ours = naive = 0
    for _ in range(TRIALS):
        base = [rng.binomial(1, p, size=k).astype(float).tolist() for p in before]
        now = [rng.binomial(1, p, size=k).astype(float).tolist() for p in after]
        est = paired_difference(base, now, rounds=ROUNDS, seed=int(rng.integers(1 << 31)))
        ours += classify(est, MIN_EFFECT) == "regressed"
        naive += est.value < 0
    return ours / TRIALS, naive / TRIALS


def main() -> None:
    header = " | ".join(f"{k} samples" for k in SAMPLES)
    print(f"| Scenario | {header} | Naive gate (5 samples) |")
    print("|---|" + "--:|" * (len(SAMPLES) + 1))
    for i, (name, before, after) in enumerate(SCENARIOS):
        cells, naive5 = [], 0.0
        for k in SAMPLES:
            ours, naive = run(before, after, k, seed=100 * i + k)
            cells.append(f"{ours:.0%}")
            if k == 5:
                naive5 = naive
        print(f"| {name} | {' | '.join(cells)} | {naive5:.0%} |")
    print(
        f"\n{TRIALS} simulated runs per cell, min_effect = {MIN_EFFECT * 100:g} points. "
        "Cells show how often the check fails."
    )


if __name__ == "__main__":
    main()
