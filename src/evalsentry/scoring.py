"""Scores one sample with all of a case's scorers, cheapest first.

The sample's quality score is the weighted mean of its scorers' scores. Budget
scorers have weight 0 by default: cost and latency are gated separately, so a
slow answer does not look like a wrong one. The sample passes only if every
scorer that ran passed.

The judge is the expensive scorer. When a cheaper scorer has already failed the
sample, the judge is skipped (unless ``always_run`` is set) and counted as a
score of 0: the sample is failing either way, and counting the skipped judge as
zero keeps the score comparable between samples where it ran and where it did not.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from evalsentry.cases import Case
from evalsentry.scorers import Observation, ScoreResult, score_local
from evalsentry.scorers.specs import JudgeSpec

JudgeFn = Callable[[JudgeSpec, Case, Observation], Awaitable[ScoreResult]]


def stop_reason_failure(stop_reason: str, detail: str | None) -> ScoreResult | None:
    """A refusal or a truncated answer fails the sample whatever the scorers say."""
    if stop_reason == "refusal":
        reason = "the model refused" + (f" ({detail})" if detail else "")
    elif stop_reason == "max_tokens":
        reason = "the answer was cut off at max_tokens; raise provider.max_tokens"
    else:
        return None
    return ScoreResult(
        scorer="completion", kind="deterministic", passed=False, score=0.0, reason=reason
    )


async def score_sample(case: Case, obs: Observation, judge: JudgeFn | None) -> list[ScoreResult]:
    results: list[ScoreResult] = []
    for spec in case.ordered_scorers():
        if not isinstance(spec, JudgeSpec):
            results.append(score_local(spec, obs, case.expected))
            continue
        failed = [r.scorer for r in results if not r.passed and not r.skipped]
        if judge is None:
            results.append(
                ScoreResult(
                    scorer=spec.label,
                    kind="judge",
                    passed=True,
                    score=1.0,
                    weight=0.0,
                    skipped=True,
                    reason="no judge configured; not scored",
                )
            )
        elif failed and not spec.always_run:
            results.append(
                ScoreResult(
                    scorer=spec.label,
                    kind="judge",
                    passed=False,
                    score=0.0,
                    weight=spec.weight,
                    skipped=True,
                    reason=f"skipped: already failed {', '.join(failed)}",
                )
            )
        else:
            results.append(await judge(spec, case, obs))
    return results


def aggregate(results: list[ScoreResult]) -> tuple[float, bool]:
    """The sample's quality score and whether it passed."""
    passed = all(r.passed for r in results)
    weighted = [(r.score, r.weight) for r in results if r.weight > 0]
    total_weight = sum(w for _, w in weighted)
    if total_weight == 0:
        return (1.0 if passed else 0.0), passed
    return sum(s * w for s, w in weighted) / total_weight, passed
