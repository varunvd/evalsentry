import asyncio
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pytest

from evalsentry.agreement import (
    ExampleVerdict,
    LabelledExample,
    check_agreement,
    collect_rubrics,
    load_labels,
    summarise,
)
from evalsentry.cache import ResponseCache
from evalsentry.cases import Suite
from evalsentry.config import JudgeConfig
from evalsentry.errors import ConfigError
from evalsentry.gateway import CallLog, Gateway, RateLimiter
from evalsentry.judge import JUDGE_SYSTEM, VERDICT_SCHEMA, judge_answer
from evalsentry.providers.base import CompletionRequest
from evalsentry.scorers.specs import JudgeSpec
from evalsentry.stats import Confusion, cohen_kappa
from tests.fakes import FakeProvider

CONFIG = JudgeConfig(model="judge-model", min_examples=4)
EMPATHY = "5: acknowledges the customer's frustration. 1: ignores it."


def answer_of(request: CompletionRequest) -> str:
    match = re.search(r"<answer>\n(.*)\n</answer>", request.messages[0].content, re.DOTALL)
    assert match is not None
    return match.group(1)


def kind_judge(request: CompletionRequest, n: int) -> str:
    """Scores 5 when the answer says sorry, 2 otherwise."""
    score = 5 if "sorry" in answer_of(request).lower() else 2
    return json.dumps({"reasoning": f"saw {answer_of(request)!r}", "score": score})


def gateway(tmp_path: Path, script: Any) -> tuple[Gateway, FakeProvider]:
    provider = FakeProvider(script)
    gw = Gateway(
        provider=provider,
        cache=ResponseCache(tmp_path),
        limiter=RateLimiter(100_000),
        log=CallLog(None),
    )
    return gw, provider


def grade(gw: Gateway, output: str, **spec: Any) -> Any:
    fields: dict[str, Any] = {"rubric": EMPATHY, "rubric_name": "empathy", **spec}
    return asyncio.run(
        judge_answer(
            gw,
            CONFIG,
            JudgeSpec(**fields),
            case_id="c1",
            case_input={"ticket": "Late again!"},
            output=output,
        )
    )


class TestJudge:
    def test_request_contents(self, tmp_path: Path) -> None:
        gw, provider = gateway(tmp_path, kind_judge)
        grade(gw, '{"reply": "So sorry!", "category": "x"}', field="reply", reference="Apologise")
        req = provider.calls[0]
        assert req.model == "judge-model"
        assert req.system == JUDGE_SYSTEM
        assert req.output_schema == VERDICT_SCHEMA
        body = req.messages[0].content
        assert EMPATHY in body
        assert "ticket: Late again!" in body
        assert "<reference>\nApologise\n</reference>" in body
        assert answer_of(req) == "So sorry!"  # only the judged field

    def test_pass_and_fail(self, tmp_path: Path) -> None:
        gw, _ = gateway(tmp_path, kind_judge)
        good = grade(gw, "I'm so sorry about this.")
        bad = grade(gw, "Refund issued.")
        assert (good.passed, good.score) == (True, 1.0)
        assert (bad.passed, bad.score) == (False, 0.25)
        assert good.scorer == "judge:empathy"
        assert bad.reason.startswith("2/5 (pass ≥4): saw")
        assert good.cost_usd is None  # the fake model has no price

    def test_pass_score_is_configurable(self, tmp_path: Path) -> None:
        gw, _ = gateway(tmp_path, kind_judge)
        assert grade(gw, "Refund issued.", pass_score=2).passed

    def test_same_answer_judged_once(self, tmp_path: Path) -> None:
        gw, provider = gateway(tmp_path, kind_judge)
        grade(gw, "sorry")
        grade(gw, "sorry")
        assert len(provider.calls) == 1

    @pytest.mark.parametrize(
        "reply",
        ["not json", json.dumps({"reasoning": "x", "score": 9}), json.dumps({"score": 3})],
    )
    def test_unreadable_verdict_is_left_out(self, tmp_path: Path, reply: str) -> None:
        gw, _ = gateway(tmp_path, lambda r, n: reply)
        result = grade(gw, "sorry")
        assert result.skipped
        assert result.weight == 0.0
        assert "not a valid verdict" in result.reason

    def test_judge_refusal_is_left_out(self, tmp_path: Path) -> None:
        gw, _ = gateway(tmp_path, lambda r, n: ("", "refusal"))
        result = grade(gw, "sorry")
        assert result.skipped
        assert "refusal" in result.reason

    def test_missing_field_fails_without_a_call(self, tmp_path: Path) -> None:
        gw, provider = gateway(tmp_path, kind_judge)
        result = grade(gw, '{"category": "x"}', field="reply")
        assert not result.passed
        assert "nothing to judge" in result.reason
        assert provider.calls == []


class TestKappa:
    def test_known_value(self) -> None:
        c = Confusion(both_pass=20, both_fail=15, judge_pass_human_fail=10, judge_fail_human_pass=5)
        assert c.agreement == pytest.approx(0.7)
        assert cohen_kappa(c) == pytest.approx(0.4)

    def test_rubber_stamp_judge_scores_zero(self) -> None:
        # 90% agreement, but only because 90% of answers are good: kappa is 0.
        pairs = [(True, True)] * 9 + [(False, True)]
        c = Confusion.of(pairs)
        assert c.agreement == pytest.approx(0.9)
        assert cohen_kappa(c) == pytest.approx(0.0)

    def test_perfect_and_opposite(self) -> None:
        assert cohen_kappa(Confusion.of([(True, True), (False, False)])) == 1.0
        assert cohen_kappa(Confusion.of([(True, False), (False, True)])) == -1.0

    def test_undefined(self) -> None:
        assert cohen_kappa(Confusion.of([(True, True)] * 3)) is None
        assert cohen_kappa(Confusion.of([])) is None


def verdicts(pairs: Sequence[tuple[bool, bool | None]]) -> list[ExampleVerdict]:
    return [
        ExampleVerdict(
            id=f"e{i}",
            rubric="empathy",
            human_pass=h,
            judge_pass=j,
            judge_reason="",
            agree=None if j is None else h == j,
        )
        for i, (h, j) in enumerate(pairs)
    ]


class TestTrust:
    def test_trusted(self) -> None:
        r = summarise("empathy", verdicts([(True, True), (False, False)] * 3), CONFIG)
        assert r.trusted
        assert r.kappa == 1.0
        assert r.scorer_label == "judge:empathy"

    def test_too_few_examples(self) -> None:
        r = summarise("empathy", verdicts([(True, True), (False, False)]), CONFIG)
        assert not r.trusted
        assert "need 4" in r.reason

    def test_one_sided_labels(self) -> None:
        r = summarise("empathy", verdicts([(True, True)] * 6), CONFIG)
        assert not r.trusted
        assert "both pass and fail" in r.reason

    def test_low_kappa(self) -> None:
        pairs = [
            (True, True),
            (True, True),
            (False, True),
            (False, True),
            (False, False),
            (True, False),
        ]
        r = summarise("empathy", verdicts(pairs), CONFIG)
        assert not r.trusted
        assert "below 0.60" in r.reason
        assert r.judge_too_lenient == 2
        assert r.judge_too_strict == 1

    def test_unscored_examples_do_not_count(self) -> None:
        pairs: list[tuple[bool, bool | None]] = [(True, True), (False, False)] * 2 + [
            (True, None)
        ] * 4
        r = summarise("empathy", verdicts(pairs), CONFIG)
        assert r.scored == 4
        assert r.examples == 8


def example(
    i: int, output: str, label: Literal["pass", "fail"], rubric: str = "empathy"
) -> LabelledExample:
    return LabelledExample(
        id=f"ex{i}",
        rubric=rubric,
        input={"ticket": "late"},
        output=output,
        label=label,
    )


def test_check_agreement_end_to_end(tmp_path: Path) -> None:
    gw, _ = gateway(tmp_path, kind_judge)
    examples = [
        example(1, "So sorry for the wait.", "pass"),
        example(2, "Sorry, we'll fix it today.", "pass"),
        example(3, "Your refund is processed.", "fail"),
        example(4, "Read the FAQ.", "fail"),
        # People found this one cold despite the apology: the judge disagrees.
        example(5, "Sorry. Policy says no.", "fail"),
        example(6, "Thanks for your patience, it ships today.", "pass"),
    ]
    report = asyncio.run(check_agreement(gw, CONFIG, examples, {"empathy": EMPATHY}))
    empathy = report.rubrics[0]
    assert empathy.scored == 6
    assert empathy.agreement == pytest.approx(4 / 6)
    assert empathy.judge_too_lenient == 1
    assert empathy.judge_too_strict == 1
    assert not empathy.trusted
    assert report.trusted_scorers == frozenset()
    wrong = sorted(v.id for v in report.examples if v.agree is False)
    assert wrong == ["ex5", "ex6"]


class TestLabelsFile:
    def suite(self, rubrics: dict[str, str]) -> Suite:
        return Suite(name="s", path=Path("s.yaml"), cases=[], rubrics=rubrics)

    def test_load(self, tmp_path: Path) -> None:
        path = tmp_path / "labels.yaml"
        path.write_text(
            "examples:\n"
            "  - {id: a, rubric: empathy, input: hi, output: sorry, label: pass}\n"
            "  - {id: b, rubric: extra, input: hi, output: 'No.', label: fail}\n"
            "rubrics:\n  extra: Be polite.\n"
        )
        examples, rubrics = load_labels(path, [self.suite({"empathy": EMPATHY})])
        assert [e.id for e in examples] == ["a", "b"]
        assert rubrics == {"empathy": EMPATHY, "extra": "Be polite."}

    def test_unknown_rubric(self, tmp_path: Path) -> None:
        path = tmp_path / "labels.yaml"
        path.write_text("examples:\n  - {id: a, rubric: tone, input: hi, output: x, label: pass}\n")
        with pytest.raises(ConfigError, match="unknown rubric"):
            load_labels(path, [self.suite({"empathy": EMPATHY})])

    def test_bad_label(self, tmp_path: Path) -> None:
        path = tmp_path / "labels.yaml"
        path.write_text(
            "examples:\n  - {id: a, rubric: empathy, input: hi, output: x, label: ok}\n"
        )
        with pytest.raises(ConfigError, match="label"):
            load_labels(path, [self.suite({"empathy": EMPATHY})])

    def test_conflicting_rubric_text(self) -> None:
        with pytest.raises(ConfigError, match="different text"):
            collect_rubrics([self.suite({"empathy": "A"}), self.suite({"empathy": "B"})], {})
