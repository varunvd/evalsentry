"""What a scorer receives and what it returns."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from evalsentry.scorers.specs import ScorerKind


class Observation(BaseModel):
    """One sample of model output, with what it cost."""

    model_config = ConfigDict(frozen=True)

    output: str
    cost_usd: float | None = None
    latency_ms: float | None = None


class ScoreResult(BaseModel):
    """A scorer's verdict on one sample, with the reason for it."""

    model_config = ConfigDict(frozen=True)

    scorer: str
    kind: ScorerKind
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str
    weight: float = 1.0
    skipped: bool = False
    cost_usd: float | None = Field(default=None, description="Model cost, for judge scorers.")


_FENCE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n(.*?)\n\s*```\s*$", re.DOTALL)
_MISSING = object()


class ExtractError(ValueError):
    """A field could not be read from the output."""


def parse_json(text: str) -> Any:
    """Parse model output as JSON, accepting one surrounding Markdown code fence.

    Models often wrap JSON in a ```json fence even when told not to. Accepting the
    fence keeps format-only noise out of every field-level scorer; a scorer that
    cares about the exact raw output can use ``exact`` or ``regex`` instead.
    """
    match = _FENCE.match(text)
    body = match.group(1) if match else text
    try:
        return json.loads(body)
    except json.JSONDecodeError as e:
        raise ExtractError(f"output is not valid JSON ({e.msg} at line {e.lineno})") from e


def get_path(data: Any, path: str) -> Any:
    """Read a dot path such as ``customer.order_id`` or ``items.0.sku``."""
    current = data
    for part in path.split("."):
        if isinstance(current, dict):
            current = current.get(part, _MISSING)
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            current = _MISSING
        if current is _MISSING:
            raise ExtractError(f"field {path!r} is missing from the output")
    return current


def extract(output: str, field: str | None) -> Any:
    """The whole output when ``field`` is None, otherwise that JSON field."""
    if field is None:
        return output
    return get_path(parse_json(output), field)


def as_text(value: Any) -> str:
    """Render an extracted value as text for string scorers."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def expected_value(expected: Any, field: str | None) -> Any:
    """The expected value for ``field``: a key of a mapping, or the whole value."""
    if field is None or not isinstance(expected, dict):
        return expected
    try:
        return get_path(expected, field)
    except ExtractError:
        return None
