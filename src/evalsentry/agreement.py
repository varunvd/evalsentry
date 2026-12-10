"""Checks the judge against human labels before its scores may gate anything.

A judge is a model too, and it can be wrong in systematic ways: too lenient, too
harsh, fooled by confident wording. So evalsentry keeps a small set of answers
that people have labelled *pass* or *fail* for a rubric, asks the judge to grade
the same answers, and measures how often they agree.

A rubric's judge scores count towards the gate only when:

* it has at least ``judge.min_examples`` labelled examples (default 10),
* the labels include both passes and fails (otherwise agreement says nothing
  about whether the judge can tell them apart), and
* Cohen's kappa between judge and people is at least ``judge.min_agreement``
  (default 0.6, conventionally "substantial" agreement).

Otherwise the judge's scores are still shown in reports, marked as advisory, and
left out of the quality score that the gate uses. A judge with no labels at all
is never trusted to gate.

The labels file::

    examples:
      - id: angry-refund-cold
        rubric: empathy            # a rubric name from a suite file
        input: {ticket: "This is the third time my order is late..."}
        output: '{"reply": "Your refund has been processed."}'
        field: reply               # optional: judge this JSON field only
        label: fail                # pass | fail
        note: Ignores the customer's frustration entirely.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evalsentry.cases import CaseInput, Suite
from evalsentry.config import JudgeConfig, format_validation_error, read_yaml
from evalsentry.errors import ConfigError
from evalsentry.gateway import Gateway
from evalsentry.judge import judge_answer
from evalsentry.scorers.specs import JudgeSpec
from evalsentry.stats import Confusion, cohen_kappa, wilson_interval


class LabelledExample(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    rubric: str
    input: CaseInput
    output: str
    field: str | None = None
    reference: str | None = None
    pass_score: int = Field(default=4, ge=1, le=5)
    label: Literal["pass", "fail"]
    note: str | None = None


class LabelsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rubrics: dict[str, str] = Field(default_factory=dict)
    examples: list[LabelledExample] = Field(min_length=1)


class ExampleVerdict(BaseModel):
    id: str
    rubric: str
    human_pass: bool
    judge_pass: bool | None
    judge_reason: str
    agree: bool | None
    note: str | None = None


class RubricAgreement(BaseModel):
    rubric: str
    examples: int
    scored: int
    agreement: float | None
    agreement_low: float | None = None
    agreement_high: float | None = None
    kappa: float | None
    judge_too_lenient: int = Field(description="Judge passed what people failed.")
    judge_too_strict: int = Field(description="Judge failed what people passed.")
    trusted: bool
    reason: str

    @property
    def scorer_label(self) -> str:
        return f"judge:{self.rubric}"


class AgreementReport(BaseModel):
    judge_model: str
    created_at: datetime
    min_agreement: float
    min_examples: int
    rubrics: list[RubricAgreement]
    overall: RubricAgreement
    examples: list[ExampleVerdict]

    @property
    def trusted_scorers(self) -> frozenset[str]:
        """Scorer labels (``judge:<rubric>``) whose scores may gate."""
        return frozenset(r.scorer_label for r in self.rubrics if r.trusted)


def collect_rubrics(suites: list[Suite], extra: dict[str, str]) -> dict[str, str]:
    """Named rubrics from every suite, so labels are checked against the exact text."""
    rubrics: dict[str, str] = dict(extra)
    for suite in suites:
        for name, text in suite.rubrics.items():
            if name in rubrics and rubrics[name].strip() != text.strip():
                raise ConfigError(
                    f"rubric {name!r} has different text in {suite.path} and elsewhere; "
                    "give the two rubrics different names"
                )
            rubrics[name] = text
    return rubrics


def load_labels(path: Path, suites: list[Suite]) -> tuple[list[LabelledExample], dict[str, str]]:
    raw = read_yaml(path)
    try:
        parsed = LabelsFile.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(format_validation_error(e, path)) from e
    rubrics = collect_rubrics(suites, parsed.rubrics)
    unknown = sorted({ex.rubric for ex in parsed.examples} - rubrics.keys())
    if unknown:
        raise ConfigError(f"{path}: unknown rubric(s) {', '.join(unknown)}")
    ids = [ex.id for ex in parsed.examples]
    if dupes := sorted({i for i in ids if ids.count(i) > 1}):
        raise ConfigError(f"{path}: duplicate example ids: {', '.join(dupes)}")
    return parsed.examples, rubrics


def summarise(rubric: str, verdicts: list[ExampleVerdict], config: JudgeConfig) -> RubricAgreement:
    scored = [v for v in verdicts if v.judge_pass is not None]
    confusion = Confusion.of([(v.human_pass, bool(v.judge_pass)) for v in scored])
    kappa = cohen_kappa(confusion)
    agreement = confusion.agreement
    low = high = None
    if scored:
        low, high = wilson_interval(confusion.both_pass + confusion.both_fail, len(scored))

    human = {v.human_pass for v in scored}
    if len(scored) < config.min_examples:
        trusted, reason = False, f"only {len(scored)} scored examples; need {config.min_examples}"
    elif len(human) < 2:
        trusted, reason = False, "labels are all the same; add examples of both pass and fail"
    elif kappa is None or kappa < config.min_agreement:
        shown = "undefined" if kappa is None else f"{kappa:.2f}"
        trusted, reason = False, f"kappa {shown} is below {config.min_agreement:.2f}"
    else:
        trusted, reason = True, f"kappa {kappa:.2f} ≥ {config.min_agreement:.2f}"
    return RubricAgreement(
        rubric=rubric,
        examples=len(verdicts),
        scored=len(scored),
        agreement=agreement,
        agreement_low=low,
        agreement_high=high,
        kappa=kappa,
        judge_too_lenient=confusion.judge_pass_human_fail,
        judge_too_strict=confusion.judge_fail_human_pass,
        trusted=trusted,
        reason=reason,
    )


async def check_agreement(
    gateway: Gateway,
    config: JudgeConfig,
    examples: list[LabelledExample],
    rubrics: dict[str, str],
) -> AgreementReport:
    async def grade(ex: LabelledExample) -> ExampleVerdict:
        spec = JudgeSpec(
            rubric=rubrics[ex.rubric],
            rubric_name=ex.rubric,
            field=ex.field,
            reference=ex.reference,
            pass_score=ex.pass_score,
        )
        result = await judge_answer(
            gateway, config, spec, case_id=f"label:{ex.id}", case_input=ex.input, output=ex.output
        )
        judge_pass = None if result.skipped else result.passed
        human_pass = ex.label == "pass"
        return ExampleVerdict(
            id=ex.id,
            rubric=ex.rubric,
            human_pass=human_pass,
            judge_pass=judge_pass,
            judge_reason=result.reason,
            agree=None if judge_pass is None else judge_pass == human_pass,
            note=ex.note,
        )

    verdicts = list(await asyncio.gather(*(grade(ex) for ex in examples)))
    per_rubric = [
        summarise(name, [v for v in verdicts if v.rubric == name], config)
        for name in sorted({v.rubric for v in verdicts})
    ]
    overall = summarise("all", verdicts, config)
    return AgreementReport(
        judge_model=config.model,
        created_at=datetime.now(UTC),
        min_agreement=config.min_agreement,
        min_examples=config.min_examples,
        rubrics=per_rubric,
        overall=overall,
        examples=verdicts,
    )
