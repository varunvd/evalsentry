"""Scorer definitions as they appear in test-case files.

Each scorer has a ``type`` and its own options. The ``kind`` property sorts them
by cost: deterministic scorers are free and run first, budget scorers read the
recorded cost and latency, and the judge makes a model call, so it runs last and
can be skipped when a cheaper scorer has already failed the sample.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ScorerKind = Literal["deterministic", "budget", "judge"]

KIND_ORDER: dict[ScorerKind, int] = {"deterministic": 0, "budget": 1, "judge": 2}


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    name: str | None = Field(default=None, description="Label shown in reports.")
    weight: float = Field(default=1.0, ge=0.0, description="Weight in the case's quality score.")

    @property
    def kind(self) -> ScorerKind:
        return "deterministic"

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        field = getattr(self, "field", None)
        type_ = getattr(self, "type")  # noqa: B009 - every subclass defines it
        return f"{type_}:{field}" if field else str(type_)


class ExactSpec(_Spec):
    """The output, or one JSON field of it, equals a value exactly."""

    type: Literal["exact"] = "exact"
    field: str | None = None
    value: Any = Field(default=None, description="Defaults to the case's expected value.")
    case_sensitive: bool = True
    strip: bool = True


class JsonMatchSpec(_Spec):
    """Named fields of the JSON output equal the case's expected values.

    The score is the share of fields that match; the scorer passes when that share
    reaches ``min_score`` (all fields by default).
    """

    type: Literal["json_match"] = "json_match"
    fields: list[str] | None = Field(
        default=None, description="Dot paths to compare. Defaults to every expected key."
    )
    case_sensitive: bool = False
    min_score: float = Field(default=1.0, ge=0.0, le=1.0)


class JsonSchemaSpec(_Spec):
    """The output parses as JSON and is valid against a JSON Schema."""

    type: Literal["json_schema"] = "json_schema"
    json_schema: dict[str, Any] = Field(alias="schema")


class RegexSpec(_Spec):
    """The output, or a field of it, matches (or must not match) a pattern."""

    type: Literal["regex"] = "regex"
    pattern: str
    field: str | None = None
    must_match: bool = True
    ignore_case: bool = False

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as e:
            raise ValueError(f"invalid regular expression: {e}") from e
        return v


class ContainsSpec(_Spec):
    """The output contains all (or any) of the given strings."""

    type: Literal["contains"] = "contains"
    values: list[str] = Field(min_length=1)
    field: str | None = None
    mode: Literal["all", "any"] = "all"
    case_sensitive: bool = False


class NotContainsSpec(_Spec):
    """The output contains none of the given strings."""

    type: Literal["not_contains"] = "not_contains"
    values: list[str] = Field(min_length=1)
    field: str | None = None
    case_sensitive: bool = False


class NumericSpec(_Spec):
    """A number in the output is within a tolerance of the expected value."""

    type: Literal["numeric"] = "numeric"
    field: str | None = None
    value: float | None = Field(default=None, description="Defaults to the expected value.")
    abs_tol: float = Field(default=0.0, ge=0.0)
    rel_tol: float = Field(default=0.0, ge=0.0)


class CostSpec(_Spec):
    """The call cost no more than ``max_usd``."""

    type: Literal["cost"] = "cost"
    max_usd: float = Field(gt=0.0)
    weight: float = Field(default=0.0, ge=0.0)

    @property
    def kind(self) -> ScorerKind:
        return "budget"


class LatencySpec(_Spec):
    """The call took no more than ``max_ms`` milliseconds."""

    type: Literal["latency"] = "latency"
    max_ms: float = Field(gt=0.0)
    weight: float = Field(default=0.0, ge=0.0)

    @property
    def kind(self) -> ScorerKind:
        return "budget"


class JudgeSpec(_Spec):
    """An LLM judge grades the output against a written rubric, from 1 to 5.

    In a suite file, ``rubric`` names a rubric from the file's ``rubrics`` section
    and ``rubric_text`` gives one inline. The loader stores the text in ``rubric``
    and the name, if any, in ``rubric_name``.
    """

    type: Literal["judge"] = "judge"
    rubric: str = Field(min_length=1)
    rubric_name: str | None = None
    field: str | None = Field(default=None, description="Judge only this JSON field.")
    reference: str | None = Field(
        default=None, description="What a good answer to this case contains, for the judge."
    )
    pass_score: int = Field(default=4, ge=1, le=5)
    always_run: bool = Field(
        default=False, description="Run even when a cheaper scorer already failed the sample."
    )

    @property
    def kind(self) -> ScorerKind:
        return "judge"

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        return f"judge:{self.rubric_name}" if self.rubric_name else "judge"


ScorerSpec = Annotated[
    ExactSpec
    | JsonMatchSpec
    | JsonSchemaSpec
    | RegexSpec
    | ContainsSpec
    | NotContainsSpec
    | NumericSpec
    | CostSpec
    | LatencySpec
    | JudgeSpec,
    Field(discriminator="type"),
]
