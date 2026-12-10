import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter

from evalsentry.cache import ResponseCache
from evalsentry.cases import Case
from evalsentry.gateway import CallLog, Gateway, RateLimiter
from evalsentry.prompts import Prompt
from evalsentry.providers.base import CompletionRequest, ProviderError
from evalsentry.results import RunResult
from evalsentry.runner import RunSettings, Target, run_matrix
from evalsentry.scorers import Observation, ScoreResult, ScorerSpec
from evalsentry.scorers.specs import JudgeSpec
from evalsentry.scoring import aggregate, score_sample
from tests.fakes import FakeProvider, Script

_specs = TypeAdapter(list[ScorerSpec])


def make_case(case_id: str, expected: dict[str, Any], scorers: list[dict[str, Any]]) -> Case:
    return Case(
        id=case_id,
        suite="refunds",
        input={"ticket": f"ticket {case_id}"},
        expected=expected,
        scorers=_specs.validate_python(scorers),
    )


CASES = [
    make_case("c1", {"category": "refund"}, [{"type": "json_match"}]),
    make_case("c2", {"category": "shipping"}, [{"type": "json_match"}]),
]

TARGET = Target(
    prompt=Prompt.parse("v1", "<!-- system -->\nTriage.\n<!-- user -->\n{{ticket}}"),
    model="claude-sonnet-5-5",
    prompt_sha="abc",
)


def answer(category: str) -> str:
    return json.dumps({"category": category})


def run(
    tmp_path: Path, script: Script, *, repeats: int = 3, offline: bool = False, cases: Any = None
) -> tuple[RunResult, FakeProvider]:
    provider = FakeProvider(script)
    gateway = Gateway(
        provider=provider,
        cache=ResponseCache(tmp_path / "cache"),
        limiter=RateLimiter(100_000),
        log=CallLog(None),
        offline=offline,
    )
    result = asyncio.run(
        run_matrix(
            targets=[TARGET],
            cases=cases or CASES,
            settings=RunSettings(repeats=repeats, max_tokens=500),
            gateway=gateway,
        )
    )
    return result, provider


def right(request: CompletionRequest, n: int) -> str:
    return answer("refund" if "c1" in request.messages[0].content else "shipping")


def test_all_correct(tmp_path: Path) -> None:
    result, provider = run(tmp_path, right)
    assert len(provider.calls) == 6
    assert [c.case_id for c in result.cases] == ["c1", "c2"]
    for case in result.cases:
        assert len(case.samples) == 3
        assert case.mean_score == 1.0
        assert case.pass_rate == 1.0
        assert case.median_cost is not None
    assert result.complete
    assert result.totals.calls == 6
    assert result.variants[0].label == "v1 @ claude-sonnet-5-5"


def test_samples_are_independent_and_in_order(tmp_path: Path) -> None:
    # Every call returns a different answer; sample i of each case must keep its own.
    def flaky(request: CompletionRequest, n: int) -> str:
        return answer("refund" if n % 2 == 0 else "other")

    result, _ = run(tmp_path, flaky, repeats=4, cases=[CASES[0]])
    case = result.cases[0]
    assert [s.sample for s in case.samples] == [0, 1, 2, 3]
    assert case.pass_rate == 0.5


def test_rerun_is_served_from_cache(tmp_path: Path) -> None:
    first, _ = run(tmp_path, right)
    second, provider = run(tmp_path, lambda r, n: answer("wrong"))
    assert provider.calls == []
    assert second.totals.cache_hits == 6
    assert second.totals.spent_usd == 0
    assert [c.mean_score for c in second.cases] == [c.mean_score for c in first.cases]


def test_offline_miss_marks_run_incomplete(tmp_path: Path) -> None:
    result, provider = run(tmp_path, right, offline=True)
    assert provider.calls == []
    assert not result.complete
    assert result.totals.errors == 6
    sample = result.cases[0].samples[0]
    assert sample.score is None
    assert sample.error is not None
    assert "Run without --offline" in sample.error


def test_transient_error_leaves_sample_unscored(tmp_path: Path) -> None:
    def outage_on_first(request: CompletionRequest, n: int) -> str | ProviderError:
        return ProviderError("overloaded", transient=True) if n == 0 else right(request, n)

    result, _ = run(tmp_path, outage_on_first)
    assert result.totals.errors == 1
    scored = [s for c in result.cases for s in c.samples if s.score is not None]
    assert len(scored) == 5
    assert all(s.score == 1.0 for s in scored)


def test_fatal_error_stops_the_run(tmp_path: Path) -> None:
    with pytest.raises(ProviderError, match="bad key"):
        run(tmp_path, lambda r, n: ProviderError("bad key", transient=False))


def test_refusal_and_truncation_are_scored_failures(tmp_path: Path) -> None:
    def misbehave(request: CompletionRequest, n: int) -> tuple[str, Any]:
        return (answer("refund"), "max_tokens") if n % 2 else ("", "refusal")

    result, _ = run(tmp_path, misbehave, repeats=2, cases=[CASES[0]])
    samples = result.cases[0].samples
    assert all(s.passed is False and s.error is None for s in samples)
    assert "refused" in samples[0].scores[0].reason
    assert "cut off at max_tokens" in samples[1].scores[0].reason
    # The truncated answer still had the right category: partial credit, not zero.
    assert samples[1].score == 0.5


def test_results_round_trip(tmp_path: Path) -> None:
    result, _ = run(tmp_path, right)
    path = result.save(tmp_path / "run.json")
    loaded = RunResult.load(path)
    assert loaded == result


class TestScoring:
    def _case(self, **judge: Any) -> Case:
        return make_case(
            "c",
            {"category": "refund"},
            [{"type": "judge", "rubric": "Be kind.", **judge}, {"type": "json_match"}],
        )

    def test_judge_runs_last_and_is_skipped_after_a_failure(self) -> None:
        calls: list[str] = []

        async def judge(spec: JudgeSpec, case: Case, obs: Observation) -> ScoreResult:
            calls.append(obs.output)
            return ScoreResult(scorer="judge", kind="judge", passed=True, score=1, reason="ok")

        bad = asyncio.run(score_sample(self._case(), Observation(output=answer("x")), judge))
        assert [r.scorer for r in bad] == ["json_match", "judge"]
        assert bad[1].skipped
        assert not bad[1].passed
        assert calls == []
        assert aggregate(bad) == (0.0, False)

        good = asyncio.run(score_sample(self._case(), Observation(output=answer("refund")), judge))
        assert calls == [answer("refund")]
        assert aggregate(good) == (1.0, True)

    def test_always_run(self) -> None:
        async def judge(spec: JudgeSpec, case: Case, obs: Observation) -> ScoreResult:
            return ScoreResult(scorer="judge", kind="judge", passed=True, score=1, reason="ok")

        case = self._case(always_run=True)
        results = asyncio.run(score_sample(case, Observation(output=answer("x")), judge))
        assert not results[1].skipped
        assert aggregate(results) == (0.5, False)

    def test_no_judge_configured_is_left_out(self) -> None:
        results = asyncio.run(
            score_sample(self._case(), Observation(output=answer("refund")), None)
        )
        assert results[1].skipped
        assert aggregate(results) == (1.0, True)

    def test_budget_failure_fails_but_does_not_lower_score(self) -> None:
        results = [
            ScoreResult(scorer="a", kind="deterministic", passed=True, score=1, reason=""),
            ScoreResult(scorer="cost", kind="budget", passed=False, score=0, weight=0, reason=""),
        ]
        assert aggregate(results) == (1.0, False)

    def test_weights(self) -> None:
        results = [
            ScoreResult(
                scorer="a", kind="deterministic", passed=True, score=1, weight=3, reason=""
            ),
            ScoreResult(scorer="b", kind="deterministic", passed=False, score=0, reason=""),
        ]
        assert aggregate(results) == (0.75, False)
