"""Per-case cost and latency budgets."""

from __future__ import annotations

from evalsentry.scorers.base import Observation, ScoreResult
from evalsentry.scorers.specs import CostSpec, LatencySpec


def _verdict(spec: CostSpec | LatencySpec, passed: bool, reason: str) -> ScoreResult:
    return ScoreResult(
        scorer=spec.label,
        kind=spec.kind,
        passed=passed,
        score=1.0 if passed else 0.0,
        weight=spec.weight,
        reason=reason,
    )


def _not_checked(spec: CostSpec | LatencySpec, reason: str) -> ScoreResult:
    return ScoreResult(
        scorer=spec.label,
        kind=spec.kind,
        passed=True,
        score=1.0,
        weight=spec.weight,
        reason=reason,
        skipped=True,
    )


def score_cost(spec: CostSpec, obs: Observation) -> ScoreResult:
    if obs.cost_usd is None:
        return _not_checked(spec, "cost unknown (no price for this model); budget not checked")
    passed = obs.cost_usd <= spec.max_usd
    verb = "within" if passed else "over"
    return _verdict(spec, passed, f"${obs.cost_usd:.5f} is {verb} the ${spec.max_usd:.5f} budget")


def score_latency(spec: LatencySpec, obs: Observation) -> ScoreResult:
    if obs.latency_ms is None:
        return _not_checked(spec, "latency not recorded; budget not checked")
    passed = obs.latency_ms <= spec.max_ms
    verb = "within" if passed else "over"
    return _verdict(
        spec, passed, f"{obs.latency_ms:.0f} ms is {verb} the {spec.max_ms:.0f} ms budget"
    )
