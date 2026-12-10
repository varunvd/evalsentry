import json
from typing import Any

import pytest
from pydantic import TypeAdapter

from evalsentry.scorers import Observation, ScoreResult, ScorerSpec, score_local
from evalsentry.scorers.base import ExtractError, get_path, parse_json
from evalsentry.scorers.specs import JudgeSpec

_spec = TypeAdapter(ScorerSpec)


def run(
    spec: dict[str, Any], output: str | dict[str, Any], expected: Any = None, **obs: Any
) -> ScoreResult:
    text = output if isinstance(output, str) else json.dumps(output)
    return score_local(_spec.validate_python(spec), Observation(output=text, **obs), expected)


TICKET = {
    "category": "refund",
    "priority": "high",
    "order_id": "A-1042",
    "amount": 49.99,
    "reply": "Sorry about the delay. I've asked our team to refund your order.",
}


class TestParsing:
    def test_plain_json(self) -> None:
        assert parse_json('{"a": 1}') == {"a": 1}

    def test_accepts_one_code_fence(self) -> None:
        assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}

    def test_rejects_prose_around_json(self) -> None:
        with pytest.raises(ExtractError, match="not valid JSON"):
            parse_json('Here you go: {"a": 1}')

    def test_dot_paths(self) -> None:
        data = {"customer": {"orders": [{"id": "A-1"}, {"id": "A-2"}]}}
        assert get_path(data, "customer.orders.1.id") == "A-2"

    def test_missing_path(self) -> None:
        with pytest.raises(ExtractError, match=r"'customer\.name' is missing"):
            get_path({"customer": {}}, "customer.name")


class TestExact:
    def test_whole_output(self) -> None:
        assert run({"type": "exact", "value": "refund"}, "  refund\n").passed

    def test_case_sensitive_by_default(self) -> None:
        assert not run({"type": "exact", "value": "refund"}, "Refund").passed

    def test_case_insensitive(self) -> None:
        assert run({"type": "exact", "value": "refund", "case_sensitive": False}, "Refund").passed

    def test_field_uses_expected(self) -> None:
        r = run({"type": "exact", "field": "priority"}, TICKET, {"priority": "high"})
        assert r.passed
        assert r.scorer == "exact:priority"

    def test_mismatch_reason_shows_both_values(self) -> None:
        r = run({"type": "exact", "field": "priority"}, TICKET, {"priority": "low"})
        assert not r.passed
        assert r.score == 0.0
        assert "'low'" in r.reason
        assert "'high'" in r.reason

    def test_no_expected_value_fails_clearly(self) -> None:
        r = run({"type": "exact"}, "x")
        assert not r.passed
        assert "no expected value" in r.reason

    def test_non_json_output_with_field(self) -> None:
        r = run({"type": "exact", "field": "priority", "value": "high"}, "high")
        assert not r.passed
        assert "not valid JSON" in r.reason


class TestJsonMatch:
    def test_all_expected_fields(self) -> None:
        r = run({"type": "json_match"}, TICKET, {"category": "refund", "order_id": "A-1042"})
        assert r.passed
        assert r.score == 1.0

    def test_partial_credit_and_reason(self) -> None:
        expected = {"category": "refund", "priority": "low", "order_id": "B-1"}
        r = run({"type": "json_match"}, TICKET, expected)
        assert not r.passed
        assert r.score == pytest.approx(1 / 3)
        assert "1/3 fields match" in r.reason
        assert "priority" in r.reason
        assert "order_id" in r.reason

    def test_min_score_allows_partial_pass(self) -> None:
        expected = {"category": "refund", "priority": "low"}
        r = run({"type": "json_match", "min_score": 0.5}, TICKET, expected)
        assert r.passed
        assert r.score == 0.5

    def test_selected_fields_only(self) -> None:
        expected = {"category": "refund", "priority": "low"}
        assert run({"type": "json_match", "fields": ["category"]}, TICKET, expected).passed

    def test_case_insensitive_by_default(self) -> None:
        assert run({"type": "json_match"}, {"category": " Refund"}, {"category": "refund"}).passed

    def test_missing_field(self) -> None:
        r = run({"type": "json_match"}, {"category": "refund"}, {"priority": "high"})
        assert not r.passed
        assert "priority: missing" in r.reason

    def test_types_are_not_coerced(self) -> None:
        assert not run({"type": "json_match"}, {"n": "1"}, {"n": 1}).passed

    def test_needs_mapping_expected(self) -> None:
        r = run({"type": "json_match"}, TICKET, "refund")
        assert not r.passed
        assert "mapping" in r.reason


SCHEMA = {
    "type": "object",
    "required": ["category", "priority"],
    "properties": {
        "category": {"enum": ["refund", "shipping", "account"]},
        "priority": {"enum": ["low", "normal", "high", "urgent"]},
    },
}


class TestJsonSchema:
    def test_valid(self) -> None:
        assert run({"type": "json_schema", "schema": SCHEMA}, TICKET).passed

    def test_invalid_enum(self) -> None:
        r = run({"type": "json_schema", "schema": SCHEMA}, {**TICKET, "priority": "meh"})
        assert not r.passed
        assert "at priority" in r.reason

    def test_counts_extra_errors(self) -> None:
        r = run({"type": "json_schema", "schema": SCHEMA}, {})
        assert not r.passed
        assert "(+1 more)" in r.reason

    def test_not_json(self) -> None:
        assert not run({"type": "json_schema", "schema": SCHEMA}, "refund, high").passed


class TestRegex:
    def test_match_on_field(self) -> None:
        r = run({"type": "regex", "field": "order_id", "pattern": r"^[A-Z]-\d{4}$"}, TICKET)
        assert r.passed

    def test_no_match(self) -> None:
        assert not run({"type": "regex", "pattern": r"\d{6}"}, "order 1234").passed

    def test_forbidden_pattern(self) -> None:
        spec = {
            "type": "regex",
            "pattern": r"\bguarantee",
            "must_match": False,
            "ignore_case": True,
        }
        assert not run(spec, "We GUARANTEE delivery").passed
        assert run(spec, "We expect delivery Friday").passed

    def test_invalid_pattern_rejected_at_load(self) -> None:
        with pytest.raises(ValueError, match="invalid regular expression"):
            _spec.validate_python({"type": "regex", "pattern": "("})


class TestContains:
    def test_all_case_insensitive(self) -> None:
        assert run(
            {"type": "contains", "field": "reply", "values": ["SORRY", "refund"]}, TICKET
        ).passed

    def test_partial_score(self) -> None:
        r = run({"type": "contains", "values": ["sorry", "tracking number"]}, "Sorry!")
        assert not r.passed
        assert r.score == 0.5
        assert "tracking number" in r.reason

    def test_any(self) -> None:
        spec = {"type": "contains", "values": ["apolog", "sorry"], "mode": "any"}
        assert run(spec, "So sorry").passed

    def test_not_contains(self) -> None:
        spec = {"type": "not_contains", "field": "reply", "values": ["guarantee", "refunded"]}
        assert run(spec, TICKET).passed
        r = run(spec, {"reply": "Your order has been refunded."})
        assert not r.passed
        assert "refunded" in r.reason


class TestNumeric:
    def test_from_expected_within_abs_tol(self) -> None:
        spec = {"type": "numeric", "field": "amount", "abs_tol": 0.01}
        assert run(spec, TICKET, {"amount": 50.0}).passed

    def test_outside_tol(self) -> None:
        assert not run({"type": "numeric", "field": "amount"}, TICKET, {"amount": 50}).passed

    def test_rel_tol(self) -> None:
        spec = {"type": "numeric", "value": 100, "rel_tol": 0.05}
        assert run(spec, "about 104 dollars").passed
        assert not run(spec, "about 106 dollars").passed

    @pytest.mark.parametrize(
        ("text", "value"),
        [("$1,234.50 total", 1234.5), ("-3 degrees", -3), ("refund 49.99", 49.99)],
    )
    def test_number_in_text(self, text: str, value: float) -> None:
        assert run({"type": "numeric", "value": value}, text).passed

    def test_no_number(self) -> None:
        r = run({"type": "numeric", "value": 1}, "none")
        assert not r.passed
        assert "no number" in r.reason

    def test_boolean_is_not_a_number(self) -> None:
        assert not run({"type": "numeric", "field": "x", "value": 1}, {"x": True}).passed


class TestBudgets:
    def test_cost_within_and_over(self) -> None:
        assert run({"type": "cost", "max_usd": 0.01}, "x", cost_usd=0.004).passed
        r = run({"type": "cost", "max_usd": 0.01}, "x", cost_usd=0.02)
        assert not r.passed
        assert r.kind == "budget"
        assert r.weight == 0.0

    def test_unknown_cost_is_skipped_not_failed(self) -> None:
        r = run({"type": "cost", "max_usd": 0.01}, "x")
        assert r.passed
        assert r.skipped

    def test_latency(self) -> None:
        assert run({"type": "latency", "max_ms": 2000}, "x", latency_ms=1500).passed
        assert not run({"type": "latency", "max_ms": 2000}, "x", latency_ms=2500).passed


def test_judge_is_not_a_local_scorer() -> None:
    spec = JudgeSpec(rubric="Be kind.")
    with pytest.raises(TypeError, match="runner"):
        score_local(spec, Observation(output="x"), None)
    assert spec.kind == "judge"
