"""Scorers that need no model call: same input, same verdict, every time."""

from __future__ import annotations

import math
import re
from typing import Any

from jsonschema import Draft202012Validator

from evalsentry.scorers.base import (
    ExtractError,
    Observation,
    ScoreResult,
    as_text,
    expected_value,
    extract,
    get_path,
    parse_json,
)
from evalsentry.scorers.specs import (
    ContainsSpec,
    ExactSpec,
    JsonMatchSpec,
    JsonSchemaSpec,
    NotContainsSpec,
    NumericSpec,
    RegexSpec,
)

_PREVIEW = 60


def _preview(value: Any) -> str:
    text = as_text(value)
    return repr(text if len(text) <= _PREVIEW else text[: _PREVIEW - 1] + "…")


def _result(spec: Any, passed: bool, reason: str, score: float | None = None) -> ScoreResult:
    return ScoreResult(
        scorer=spec.label,
        kind=spec.kind,
        passed=passed,
        score=(1.0 if passed else 0.0) if score is None else score,
        reason=reason,
        weight=spec.weight,
    )


def _fail(spec: Any, reason: str) -> ScoreResult:
    return _result(spec, False, reason)


def _norm(value: Any, case_sensitive: bool) -> Any:
    if isinstance(value, str):
        value = value.strip()
        return value if case_sensitive else value.casefold()
    return value


def score_exact(spec: ExactSpec, obs: Observation, expected: Any) -> ScoreResult:
    want = spec.value if spec.value is not None else expected_value(expected, spec.field)
    if want is None:
        return _fail(spec, "no expected value: set 'value' or the case's 'expected'")
    try:
        got = extract(obs.output, spec.field)
    except ExtractError as e:
        return _fail(spec, str(e))
    if isinstance(got, str) and isinstance(want, str):
        a, b = (got.strip(), want.strip()) if spec.strip else (got, want)
        if not spec.case_sensitive:
            a, b = a.casefold(), b.casefold()
        same = a == b
    else:
        same = got == want
    if same:
        return _result(spec, True, f"equals {_preview(want)}")
    return _fail(spec, f"expected {_preview(want)}, got {_preview(got)}")


def score_json_match(spec: JsonMatchSpec, obs: Observation, expected: Any) -> ScoreResult:
    if not isinstance(expected, dict) or not expected:
        return _fail(spec, "json_match needs the case's 'expected' to be a mapping")
    try:
        data = parse_json(obs.output)
    except ExtractError as e:
        return _fail(spec, str(e))
    fields = spec.fields or list(expected)
    mismatches: list[str] = []
    for path in fields:
        try:
            want = get_path(expected, path)
        except ExtractError:
            mismatches.append(f"{path}: not in expected")
            continue
        try:
            got = get_path(data, path)
        except ExtractError:
            mismatches.append(f"{path}: missing")
            continue
        if _norm(got, spec.case_sensitive) != _norm(want, spec.case_sensitive):
            mismatches.append(f"{path}: expected {_preview(want)}, got {_preview(got)}")
    share = (len(fields) - len(mismatches)) / len(fields)
    passed = share >= spec.min_score
    if not mismatches:
        return _result(spec, True, f"all {len(fields)} fields match", share)
    matched = len(fields) - len(mismatches)
    reason = f"{matched}/{len(fields)} fields match; " + "; ".join(mismatches)
    return _result(spec, passed, reason, share)


def score_json_schema(spec: JsonSchemaSpec, obs: Observation) -> ScoreResult:
    try:
        data = parse_json(obs.output)
    except ExtractError as e:
        return _fail(spec, str(e))
    errors = sorted(
        Draft202012Validator(spec.json_schema).iter_errors(data), key=lambda e: list(e.path)
    )
    if not errors:
        return _result(spec, True, "valid against the schema")
    first = errors[0]
    where = "/".join(str(p) for p in first.path) or "(root)"
    more = f" (+{len(errors) - 1} more)" if len(errors) > 1 else ""
    return _fail(spec, f"schema violation at {where}: {first.message}{more}")


def score_regex(spec: RegexSpec, obs: Observation) -> ScoreResult:
    try:
        text = as_text(extract(obs.output, spec.field))
    except ExtractError as e:
        return _fail(spec, str(e))
    flags = re.IGNORECASE if spec.ignore_case else 0
    match = re.search(spec.pattern, text, flags)
    if spec.must_match:
        if match:
            return _result(spec, True, f"matched {_preview(match.group(0))}")
        return _fail(spec, f"no match for /{spec.pattern}/")
    if match:
        return _fail(spec, f"matched forbidden pattern: {_preview(match.group(0))}")
    return _result(spec, True, f"no match for forbidden /{spec.pattern}/")


def _find(values: list[str], text: str, case_sensitive: bool) -> tuple[list[str], list[str]]:
    haystack = text if case_sensitive else text.casefold()
    found: list[str] = []
    missing: list[str] = []
    for v in values:
        (found if (v if case_sensitive else v.casefold()) in haystack else missing).append(v)
    return found, missing


def score_contains(spec: ContainsSpec, obs: Observation) -> ScoreResult:
    try:
        text = as_text(extract(obs.output, spec.field))
    except ExtractError as e:
        return _fail(spec, str(e))
    found, missing = _find(spec.values, text, spec.case_sensitive)
    if spec.mode == "any":
        if found:
            return _result(spec, True, f"contains {found[0]!r}")
        return _fail(spec, f"contains none of {spec.values!r}")
    if not missing:
        return _result(spec, True, f"contains all {len(spec.values)} required strings")
    score = len(found) / len(spec.values)
    return _result(spec, False, f"missing {missing!r}", score)


def score_not_contains(spec: NotContainsSpec, obs: Observation) -> ScoreResult:
    try:
        text = as_text(extract(obs.output, spec.field))
    except ExtractError as e:
        return _fail(spec, str(e))
    found, _ = _find(spec.values, text, spec.case_sensitive)
    if found:
        return _fail(spec, f"contains forbidden {found!r}")
    return _result(spec, True, f"contains none of {len(spec.values)} forbidden strings")


# "1,234.50" (thousands separators) or "1234.5"; the first number in the text wins.
_NUMBER = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?")


def _to_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        match = _NUMBER.search(value)
        if match:
            try:
                return float(match.group(0).replace(",", ""))
            except ValueError:
                return None
    return None


def score_numeric(spec: NumericSpec, obs: Observation, expected: Any) -> ScoreResult:
    want = (
        spec.value if spec.value is not None else _to_number(expected_value(expected, spec.field))
    )
    if want is None:
        return _fail(spec, "no numeric expected value: set 'value' or the case's 'expected'")
    try:
        raw = extract(obs.output, spec.field)
    except ExtractError as e:
        return _fail(spec, str(e))
    got = _to_number(raw)
    if got is None:
        return _fail(spec, f"no number found in {_preview(raw)}")
    if math.isclose(got, want, rel_tol=spec.rel_tol, abs_tol=spec.abs_tol):
        return _result(spec, True, f"{got:g} is within tolerance of {want:g}")
    return _fail(spec, f"{got:g} is outside tolerance of {want:g}")
