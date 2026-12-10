"""Scorers, from cheapest to most expensive: deterministic, budget, judge."""

from __future__ import annotations

from typing import Any

from evalsentry.scorers.base import Observation, ScoreResult
from evalsentry.scorers.budget import score_cost, score_latency
from evalsentry.scorers.deterministic import (
    score_contains,
    score_exact,
    score_json_match,
    score_json_schema,
    score_not_contains,
    score_numeric,
    score_regex,
)
from evalsentry.scorers.specs import (
    ContainsSpec,
    CostSpec,
    ExactSpec,
    JsonMatchSpec,
    JsonSchemaSpec,
    JudgeSpec,
    LatencySpec,
    NotContainsSpec,
    NumericSpec,
    RegexSpec,
    ScorerSpec,
)

__all__ = ["Observation", "ScoreResult", "ScorerSpec", "score_local"]


def score_local(spec: ScorerSpec, obs: Observation, expected: Any) -> ScoreResult:
    """Run a scorer that needs no model call. The judge is run by the runner."""
    match spec:
        case ExactSpec():
            return score_exact(spec, obs, expected)
        case JsonMatchSpec():
            return score_json_match(spec, obs, expected)
        case JsonSchemaSpec():
            return score_json_schema(spec, obs)
        case RegexSpec():
            return score_regex(spec, obs)
        case ContainsSpec():
            return score_contains(spec, obs)
        case NotContainsSpec():
            return score_not_contains(spec, obs)
        case NumericSpec():
            return score_numeric(spec, obs, expected)
        case CostSpec():
            return score_cost(spec, obs)
        case LatencySpec():
            return score_latency(spec, obs)
        case JudgeSpec():
            raise TypeError("judge scorers make a model call; run them through the runner")
