"""Builds synthetic RunResults for comparison tests."""

from __future__ import annotations

from datetime import UTC, datetime

from evalsentry.results import CaseResult, RunResult, RunTotals, SampleResult, Variant
from evalsentry.scorers.base import ScoreResult

CaseSpec = tuple[str, list[float]]  # (suite, sample scores); a None score is an error


def sample(
    i: int,
    score: float | None,
    *,
    cost: float = 0.001,
    latency: float = 800.0,
    judge: float | None = None,
) -> SampleResult:
    if score is None:
        return SampleResult(sample=i, error="overloaded")
    scores = [
        ScoreResult(
            scorer="json_match", kind="deterministic", passed=score == 1, score=score, reason=""
        )
    ]
    if judge is not None:
        scores.append(
            ScoreResult(scorer="judge", kind="judge", passed=judge >= 0.75, score=judge, reason="")
        )
    total = score if judge is None else (score + judge) / 2
    return SampleResult(
        sample=i,
        output="{}",
        scores=scores,
        score=total,
        passed=all(r.passed for r in scores),
        cost_usd=cost,
        latency_ms=latency,
    )


def make_run(
    cases: dict[str, CaseSpec],
    *,
    prompt: str = "v1",
    model: str = "claude-sonnet-5-5",
    sha: str = "aaa",
    cost: float = 0.001,
    latency: float = 800.0,
    judge: dict[str, list[float]] | None = None,
    run_id: str = "run",
) -> RunResult:
    variant = Variant(prompt=prompt, model=model, prompt_sha=sha)
    results = []
    for case_id, (suite, scores) in cases.items():
        judged = (judge or {}).get(case_id)
        samples = [
            sample(
                i, s, cost=cost, latency=latency, judge=judged[i] if judged is not None else None
            )
            for i, s in enumerate(scores)
        ]
        results.append(
            CaseResult(
                case_id=case_id,
                suite=suite,
                prompt=prompt,
                model=model,
                input="x",
                samples=samples,
            )
        )
    errors = sum(1 for c in results for s in c.samples if s.error)
    return RunResult(
        run_id=run_id,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        evalsentry_version="test",
        provider="fake",
        repeats=max(len(s) for _, s in cases.values()),
        variants=[variant],
        cases=results,
        totals=RunTotals(errors=errors),
    )


def suite_of(
    name: str, n: int, scores: list[float], prefix: str | None = None
) -> dict[str, CaseSpec]:
    return {f"{prefix or name}-{i}": (name, list(scores)) for i in range(n)}
