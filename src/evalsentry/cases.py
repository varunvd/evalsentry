"""Test cases and suites, loaded from YAML.

A suite file looks like this::

    suite: refunds
    description: Customers asking for their money back.
    rubrics:
      empathy: |
        5: acknowledges the problem and says what happens next ...
    defaults:
      scorers:
        - type: json_schema
          schema_path: ../schemas/triage.json
    cases:
      - id: refund-late-parcel
        input:
          ticket: "My order #A-1042 arrived three weeks late ..."
        expected:
          category: refund
          priority: normal
        scorers:
          - type: json_match
            fields: [category, priority]
          - type: judge
            rubric: empathy

Default scorers apply to every case in the file; a case adds its own after them,
or sets ``inherit_scorers: false`` to use only its own. ``schema_path`` and
rubric names are resolved when the file is loaded, so a loaded case is
self-contained.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from evalsentry.config import Config, format_validation_error, read_yaml
from evalsentry.errors import ConfigError
from evalsentry.scorers.specs import KIND_ORDER, ScorerSpec

CaseInput = str | dict[str, Any]


class Case(BaseModel):
    """One test case: an input, what a good answer looks like, and how to score it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    suite: str
    description: str | None = None
    input: CaseInput
    expected: Any = None
    scorers: list[ScorerSpec] = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)

    def ordered_scorers(self) -> list[ScorerSpec]:
        """Scorers from cheapest to most expensive, keeping file order within a kind."""
        return sorted(self.scorers, key=lambda s: KIND_ORDER[s.kind])


class Suite(BaseModel):
    """A named group of cases, from one file."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str | None = None
    path: Path
    cases: list[Case]
    rubrics: dict[str, str] = Field(default_factory=dict)


class _RawCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str | None = None
    input: CaseInput
    expected: Any = None
    scorers: list[dict[str, Any]] = Field(default_factory=list)
    inherit_scorers: bool = True
    tags: list[str] = Field(default_factory=list)


class _RawDefaults(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scorers: list[dict[str, Any]] = Field(default_factory=list)


class _RawSuite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite: str = Field(min_length=1)
    description: str | None = None
    rubrics: dict[str, str] = Field(default_factory=dict)
    defaults: _RawDefaults = Field(default_factory=_RawDefaults)
    cases: list[_RawCase] = Field(min_length=1)

    @field_validator("suite")
    @classmethod
    def _slug(cls, v: str) -> str:
        if not v.replace("-", "").replace("_", "").isalnum():
            raise ValueError("suite names may contain letters, digits, '-' and '_' only")
        return v


def _resolve_scorer(raw: dict[str, Any], rubrics: dict[str, str], base: Path) -> dict[str, Any]:
    """Inline ``schema_path`` files and named rubrics."""
    spec = dict(raw)
    if spec.get("type") == "json_schema" and "schema_path" in spec:
        schema_file = (base / str(spec.pop("schema_path"))).resolve()
        schema = read_yaml(schema_file)  # JSON is valid YAML
        if not isinstance(schema, dict):
            raise ConfigError(f"{schema_file} must contain a JSON Schema object")
        spec["schema"] = schema
    if spec.get("type") == "json_schema" and isinstance(spec.get("schema"), dict):
        try:
            Draft202012Validator.check_schema(spec["schema"])
        except SchemaError as e:
            raise ConfigError(f"invalid JSON Schema in {base}: {e.message}") from e
    if spec.get("type") == "judge":
        if "rubric_text" in spec:
            if "rubric" in spec:
                raise ConfigError(f"a judge scorer in {base} sets both rubric and rubric_text")
            spec["rubric"] = spec.pop("rubric_text")
        else:
            name = spec.get("rubric")
            if name not in rubrics:
                known = ", ".join(sorted(rubrics)) or "none"
                raise ConfigError(
                    f"judge rubric {name!r} is not defined in the suite's rubrics "
                    f"(defined: {known}); add it under 'rubrics' or use rubric_text"
                )
            spec["rubric_name"] = name
            spec["rubric"] = rubrics[str(name)]
    return spec


def load_suite(path: Path) -> Suite:
    """Load and validate one suite file."""
    path = path.resolve()
    raw = read_yaml(path)
    try:
        parsed = _RawSuite.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(format_validation_error(e, path)) from e

    base = path.parent
    defaults = [_resolve_scorer(s, parsed.rubrics, base) for s in parsed.defaults.scorers]
    cases: list[Case] = []
    for raw_case in parsed.cases:
        own = [_resolve_scorer(s, parsed.rubrics, base) for s in raw_case.scorers]
        scorers = (defaults if raw_case.inherit_scorers else []) + own
        try:
            cases.append(
                Case.model_validate(
                    {
                        "id": raw_case.id,
                        "suite": parsed.suite,
                        "description": raw_case.description,
                        "input": raw_case.input,
                        "expected": raw_case.expected,
                        "scorers": scorers,
                        "tags": raw_case.tags,
                    }
                )
            )
        except ValidationError as e:
            raise ConfigError(
                format_validation_error(e, Path(f"{path} (case {raw_case.id!r})"))
            ) from e
    _check_unique((c.id for c in cases), f"case ids in {path}")
    return Suite(
        name=parsed.suite,
        description=parsed.description,
        path=path,
        cases=cases,
        rubrics=parsed.rubrics,
    )


def _check_unique(ids: Iterable[str], what: str) -> None:
    seen: set[str] = set()
    dupes: set[str] = set()
    for i in ids:
        (dupes if i in seen else seen).add(i)
    if dupes:
        raise ConfigError(f"duplicate {what}: {', '.join(sorted(dupes))}")


def load_suites(config: Config) -> list[Suite]:
    """Load every suite the config lists. Suite names and case ids are unique overall."""
    suites = [load_suite(config.resolve(s.path)) for s in config.suites]
    _check_unique((s.name for s in suites), "suite names")
    _check_unique((c.id for s in suites for c in s.cases), "case ids across suites")
    return suites
