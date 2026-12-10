"""The result of a run, as saved to disk and compared against a baseline.

Every sample is kept, not just averages, so a baseline can be re-analysed later
with different thresholds and the report can show every output and verdict.
"""

from __future__ import annotations

import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from evalsentry.agreement import AgreementReport
from evalsentry.errors import EvalsentryError
from evalsentry.scorers.base import ScoreResult

RESULT_FORMAT = 1


class SampleResult(BaseModel):
    """One run of one case.

    ``error`` is set when the call itself failed (outage, cache miss in offline
    mode). Such a sample has no score and is left out of the statistics: an API
    outage says nothing about the quality of a prompt. A refusal or a truncated
    answer is the model's behaviour, so it is scored, as a failure.
    """

    sample: int
    output: str | None = None
    stop_reason: str | None = None
    error: str | None = None
    scores: list[ScoreResult] = Field(default_factory=list)
    score: float | None = None
    passed: bool | None = None
    cost_usd: float | None = None
    judge_cost_usd: float | None = None
    latency_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


class CaseResult(BaseModel):
    case_id: str
    suite: str
    prompt: str
    model: str
    description: str | None = None
    input: Any
    expected: Any = None
    samples: list[SampleResult]

    @property
    def scores(self) -> list[float]:
        return [s.score for s in self.samples if s.score is not None]

    @property
    def mean_score(self) -> float | None:
        scores = self.scores
        return sum(scores) / len(scores) if scores else None

    @property
    def pass_rate(self) -> float | None:
        verdicts = [s.passed for s in self.samples if s.passed is not None]
        return sum(verdicts) / len(verdicts) if verdicts else None

    @property
    def median_cost(self) -> float | None:
        return _median([s.cost_usd for s in self.samples if s.cost_usd is not None])

    @property
    def median_latency(self) -> float | None:
        return _median([s.latency_ms for s in self.samples if s.latency_ms is not None])

    @property
    def errors(self) -> int:
        return sum(1 for s in self.samples if s.error is not None)


class Variant(BaseModel):
    """One cell of the run matrix: a prompt version on a model."""

    model_config = ConfigDict(frozen=True)

    prompt: str
    model: str
    prompt_sha: str = Field(description="Hash of the prompt file, to spot edits.")

    @property
    def label(self) -> str:
        return f"{self.prompt} @ {self.model}"


class RunTotals(BaseModel):
    calls: int = 0
    cache_hits: int = 0
    spent_usd: float = 0.0
    errors: int = 0


UNBILLED_PROVIDERS = frozenset({"claude-code"})


class RunResult(BaseModel):
    format: int = RESULT_FORMAT
    run_id: str
    created_at: datetime
    evalsentry_version: str
    git_commit: str | None = None
    provider: str
    judge_model: str | None = None
    repeats: int
    variants: list[Variant]
    cases: list[CaseResult]
    totals: RunTotals = Field(default_factory=RunTotals)
    judge_agreement: AgreementReport | None = Field(
        default=None, description="The judge checked against human labels, if configured."
    )

    @property
    def spend_label(self) -> str:
        """How to describe ``totals.spent_usd``: subscription providers are not billed."""
        return "at API prices, not billed" if self.provider in UNBILLED_PROVIDERS else "spent"

    def cases_for(self, variant: Variant) -> list[CaseResult]:
        return [c for c in self.cases if c.prompt == variant.prompt and c.model == variant.model]

    @property
    def complete(self) -> bool:
        return self.totals.errors == 0

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> RunResult:
        try:
            data = path.read_bytes()
        except FileNotFoundError as e:
            raise EvalsentryError(f"results file not found: {path}") from e
        result = cls.model_validate_json(data)
        if result.format != RESULT_FORMAT:
            raise EvalsentryError(
                f"{path} uses results format {result.format}; this version reads {RESULT_FORMAT}"
            )
        return result
