"""Compares a run with a baseline, per case, per suite and overall, and decides the gate.

The gate fails when:

* any suite's quality score has *regressed* (see :mod:`evalsentry.stats`),
  or the score over all cases has; or
* median cost or latency per sample has risen by more than its allowed share,
  and the rise is larger than the noise (the lower end of its interval is above
  the limit).

Per-case verdicts are reported to explain a suite's result, but do not gate on
their own. With 40 cases and a 95% interval, a couple of cases will look worse
by chance in almost every run; gating on single cases would fail on noise.

A run whose samples could not all be scored (outage, missing recordings) cannot
be trusted either way, so a comparison involving it fails as incomplete.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from evalsentry.config import ThresholdConfig
from evalsentry.errors import EvalsentryError
from evalsentry.results import CaseResult, RunResult, SampleResult, Variant
from evalsentry.scoring import aggregate
from evalsentry.stats import Estimate, classify, paired_difference, relative_median_change

CaseVerdict = Literal[
    "worse", "better", "same", "noise", "new", "removed", "unscored", "too few samples"
]
SuiteVerdict = Literal["regressed", "improved", "unchanged", "inconclusive", "no data"]

_CASE_LABEL: dict[str, CaseVerdict] = {
    "regressed": "worse",
    "improved": "better",
    "unchanged": "same",
    "inconclusive": "noise",
}


class Interval(BaseModel):
    value: float
    low: float
    high: float

    @classmethod
    def of(cls, estimate: Estimate) -> Interval:
        return cls(value=estimate.value, low=estimate.low, high=estimate.high)


class CaseComparison(BaseModel):
    case_id: str
    suite: str
    verdict: CaseVerdict
    baseline_mean: float | None = None
    current_mean: float | None = None
    baseline_pass_rate: float | None = None
    current_pass_rate: float | None = None
    change: Interval | None = None
    baseline_samples: int = 0
    current_samples: int = 0


class MetricChange(BaseModel):
    """Relative change in median cost or latency per sample."""

    metric: Literal["cost", "latency"]
    baseline_median: float | None
    current_median: float | None
    change: Interval | None
    limit: float
    regressed: bool


class GroupComparison(BaseModel):
    """A suite, or all cases together (name ``"all"``)."""

    name: str
    cases: int
    compared: int
    verdict: SuiteVerdict
    baseline_mean: float | None = None
    current_mean: float | None = None
    change: Interval | None = None
    baseline_pass_rate: float | None = None
    current_pass_rate: float | None = None
    cost: MetricChange | None = None
    latency: MetricChange | None = None


class Comparison(BaseModel):
    variant: Variant
    baseline_variant: Variant
    prompt_changed: bool
    excluded_judges: list[str] = Field(
        default_factory=list, description="Judge scorers left out of the score: not trusted."
    )
    thresholds: ThresholdConfig
    overall: GroupComparison
    suites: list[GroupComparison]
    cases: list[CaseComparison]
    incomplete: bool = False
    failures: list[str] = Field(default_factory=list, description="Why the gate failed.")

    @property
    def passed(self) -> bool:
        return not self.failures


class Report(BaseModel):
    """Everything `compare` produces: one comparison per variant in the run."""

    run_id: str
    baseline_run_id: str
    comparisons: list[Comparison]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.comparisons)


Trust = frozenset[str] | None
"""Judge scorer labels allowed to count; None trusts every judge."""


def sample_score(sample: SampleResult, trusted: Trust) -> float | None:
    """A sample's score, recomputed without the verdicts of untrusted judges."""
    if sample.score is None or trusted is None:
        return sample.score
    if all(r.kind != "judge" or r.scorer in trusted for r in sample.scores):
        return sample.score
    kept = [r for r in sample.scores if r.kind != "judge" or r.scorer in trusted]
    return aggregate(kept)[0] if kept else None


def _scores(case: CaseResult, trusted: Trust) -> list[float]:
    return [s for sample in case.samples if (s := sample_score(sample, trusted)) is not None]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _metric(
    metric: Literal["cost", "latency"],
    pairs: list[tuple[CaseResult, CaseResult]],
    limit: float,
    th: ThresholdConfig,
) -> MetricChange | None:
    def values(case: CaseResult) -> list[float]:
        raw = [s.cost_usd if metric == "cost" else s.latency_ms for s in case.samples]
        return [v for v in raw if v is not None]

    base = [v for b, _ in pairs for v in values(b)]
    cur = [v for _, c in pairs for v in values(c)]
    est = relative_median_change(
        base, cur, confidence=th.confidence, rounds=th.bootstrap_samples, seed=th.seed
    )
    if est is None:
        return None
    return MetricChange(
        metric=metric,
        baseline_median=statistics.median(base),
        current_median=statistics.median(cur),
        change=Interval.of(est),
        limit=limit,
        regressed=est.low > limit,
    )


def _group(
    name: str,
    pairs: list[tuple[CaseResult, CaseResult]],
    total_cases: int,
    th: ThresholdConfig,
    trusted: Trust,
) -> GroupComparison:
    scored = [
        (bs, cs)
        for b, c in pairs
        if len(bs := _scores(b, trusted)) >= th.min_samples
        and len(cs := _scores(c, trusted)) >= th.min_samples
    ]
    if not scored:
        return GroupComparison(name=name, cases=total_cases, compared=0, verdict="no data")
    est = paired_difference(
        [b for b, _ in scored],
        [c for _, c in scored],
        confidence=th.confidence,
        rounds=th.bootstrap_samples,
        seed=th.seed,
    )
    return GroupComparison(
        name=name,
        cases=total_cases,
        compared=len(scored),
        verdict=classify(est, th.min_effect),
        baseline_mean=_mean([sum(b) / len(b) for b, _ in scored]),
        current_mean=_mean([sum(c) / len(c) for _, c in scored]),
        change=Interval.of(est),
        baseline_pass_rate=_mean([r for b, _ in pairs if (r := b.pass_rate) is not None]),
        current_pass_rate=_mean([r for _, c in pairs if (r := c.pass_rate) is not None]),
        cost=_metric("cost", pairs, th.max_cost_increase, th),
        latency=_metric("latency", pairs, th.max_latency_increase, th),
    )


def _case(
    current: CaseResult | None,
    baseline: CaseResult | None,
    th: ThresholdConfig,
    trusted: Trust,
) -> CaseComparison:
    ref = current or baseline
    assert ref is not None
    base_scores = _scores(baseline, trusted) if baseline else []
    cur_scores = _scores(current, trusted) if current else []
    result = CaseComparison(
        case_id=ref.case_id,
        suite=ref.suite,
        verdict="unscored",
        baseline_mean=_mean(base_scores),
        current_mean=_mean(cur_scores),
        baseline_pass_rate=baseline.pass_rate if baseline else None,
        current_pass_rate=current.pass_rate if current else None,
        baseline_samples=len(base_scores),
        current_samples=len(cur_scores),
    )
    if baseline is None:
        return result.model_copy(update={"verdict": "new"})
    if current is None:
        return result.model_copy(update={"verdict": "removed"})
    if not base_scores or not cur_scores:
        return result
    if min(len(base_scores), len(cur_scores)) < th.min_samples:
        return result.model_copy(update={"verdict": "too few samples"})
    est = paired_difference(
        [base_scores],
        [cur_scores],
        confidence=th.confidence,
        rounds=th.bootstrap_samples,
        seed=th.seed,
    )
    verdict = _CASE_LABEL[classify(est, th.min_effect)]
    if verdict == "noise" and est.value == 0:
        verdict = "same"  # a flaky case that scored exactly as before has not moved
    return result.model_copy(update={"verdict": verdict, "change": Interval.of(est)})


def _excluded(cases: list[CaseResult], trusted: Trust) -> list[str]:
    if trusted is None:
        return []
    judges = {r.scorer for c in cases for s in c.samples for r in s.scores if r.kind == "judge"}
    return sorted(judges - trusted)


def match_baseline_variant(variant: Variant, baseline: RunResult) -> Variant:
    """The baseline variant to compare ``variant`` with.

    Same prompt name and model if present; otherwise the baseline's only variant
    for that model; otherwise the baseline's only variant.
    """
    for candidate in baseline.variants:
        if candidate.prompt == variant.prompt and candidate.model == variant.model:
            return candidate
    same_model = [v for v in baseline.variants if v.model == variant.model]
    if len(same_model) == 1:
        return same_model[0]
    if len(baseline.variants) == 1:
        return baseline.variants[0]
    known = ", ".join(v.label for v in baseline.variants)
    raise EvalsentryError(
        f"cannot tell which baseline variant to compare {variant.label} with; "
        f"the baseline has: {known}"
    )


def _signed(value: float, spec: str) -> str:
    """A signed number with a true minus sign, as in the report tables."""
    return format(value, "+" + spec).replace("-", "−")


def compare_variant(
    run: RunResult,
    variant: Variant,
    baseline: RunResult,
    thresholds: ThresholdConfig,
    *,
    trusted_judges: Trust = None,
) -> Comparison:
    base_variant = match_baseline_variant(variant, baseline)
    current = {c.case_id: c for c in run.cases_for(variant)}
    previous = {c.case_id: c for c in baseline.cases_for(base_variant)}

    case_ids = sorted(current.keys() | previous.keys())
    cases = [_case(current.get(i), previous.get(i), thresholds, trusted_judges) for i in case_ids]

    pairs = [(previous[i], current[i]) for i in case_ids if i in current and i in previous]
    by_suite: dict[str, list[tuple[CaseResult, CaseResult]]] = defaultdict(list)
    totals: dict[str, int] = defaultdict(int)
    for b, c in pairs:
        by_suite[c.suite].append((b, c))
    for case in current.values():
        totals[case.suite] += 1
    suites = [
        _group(name, by_suite.get(name, []), totals[name], thresholds, trusted_judges)
        for name in sorted(totals)
    ]
    overall = _group("all", pairs, len(current), thresholds, trusted_judges)

    failures: list[str] = []
    incomplete = any(c.errors for c in current.values()) or any(c.errors for c in previous.values())
    if incomplete:
        failures.append("some samples have no score (call errors or missing recordings)")
    if overall.verdict == "no data":
        failures.append(
            f"no case has {thresholds.min_samples}+ scored samples on both sides, "
            "so nothing could be compared; run with more --repeats"
        )
    for group in [*suites, overall]:
        if group.verdict == "regressed" and group.change is not None:
            ch = group.change
            failures.append(
                f"{group.name}: score {_signed(ch.value * 100, '.1f')} points "
                f"({thresholds.confidence:.0%} interval {_signed(ch.low * 100, '.1f')} "
                f"to {_signed(ch.high * 100, '.1f')})"
            )
    for metric in (overall.cost, overall.latency):
        if metric is not None and metric.regressed and metric.change is not None:
            failures.append(
                f"{metric.metric}: median {_signed(metric.change.value * 100, '.0f')}% "
                f"(limit +{metric.limit * 100:.0f}%)"
            )

    return Comparison(
        variant=variant,
        baseline_variant=base_variant,
        prompt_changed=variant.prompt_sha != base_variant.prompt_sha,
        excluded_judges=_excluded([*current.values(), *previous.values()], trusted_judges),
        thresholds=thresholds,
        overall=overall,
        suites=suites,
        cases=cases,
        incomplete=incomplete,
        failures=failures,
    )


def compare_runs(
    run: RunResult,
    baseline: RunResult,
    thresholds: ThresholdConfig,
    *,
    trusted_judges: Trust = None,
) -> Report:
    return Report(
        run_id=run.run_id,
        baseline_run_id=baseline.run_id,
        comparisons=[
            compare_variant(run, v, baseline, thresholds, trusted_judges=trusted_judges)
            for v in run.variants
        ],
    )
