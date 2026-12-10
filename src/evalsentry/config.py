"""The `evalsentry.yaml` config file.

Paths in the config are relative to the directory that holds the config file, so
the tool behaves the same whatever directory it is started from.

Three environment variables override the file, so CI and local runs can switch
model or provider without editing it:

* ``EVALSENTRY_PROVIDER`` replaces ``provider.name``
* ``EVALSENTRY_MODEL`` replaces ``provider.models`` with that single model
* ``EVALSENTRY_JUDGE_MODEL`` replaces ``judge.model``
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from evalsentry.errors import ConfigError

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_CONFIG_NAME = "evalsentry.yaml"


class _Strict(BaseModel):
    """Base for config models: unknown keys are an error, so typos are caught."""

    model_config = ConfigDict(extra="forbid", frozen=True)


Effort = Literal["low", "medium", "high", "xhigh", "max"]


class ProviderConfig(_Strict):
    """The provider and models under test.

    There is no ``temperature``: current Claude models reject sampling parameters,
    and evalsentry handles run-to-run variation by sampling each case several
    times instead of trying to switch it off. ``max_tokens`` includes the model's
    thinking tokens, so it is set well above the length of the visible answer.
    """

    name: str = "anthropic"
    models: list[str] = Field(default_factory=lambda: [DEFAULT_MODEL], min_length=1)
    effort: Effort | None = Field(default=None, description="Omit to use the model's default.")
    max_tokens: int = Field(default=4096, gt=0)
    max_retries: int = Field(default=3, ge=0, description="Retries on transient API errors.")
    timeout_s: float = Field(default=120.0, gt=0)


class JudgeConfig(_Strict):
    """The judge model. Configured separately from the model under test."""

    provider: str = "anthropic"
    model: str = DEFAULT_MODEL
    effort: Effort | None = None
    max_tokens: int = Field(default=2048, gt=0)
    labels: Path | None = Field(
        default=None, description="Human-labelled examples used to check the judge."
    )
    min_agreement: float = Field(
        default=0.6,
        ge=-1.0,
        le=1.0,
        description="Minimum Cohen's kappa with the human labels for judge scores to gate.",
    )
    min_examples: int = Field(
        default=10, ge=1, description="Labelled examples a rubric needs before it can gate."
    )


class PromptConfig(_Strict):
    """A version of the prompt under test."""

    name: str = Field(min_length=1)
    path: Path


class RunConfig(_Strict):
    """How cases are executed."""

    repeats: int = Field(default=5, ge=1, le=100, description="Samples per case.")
    concurrency: int = Field(default=8, ge=1)
    requests_per_minute: int = Field(default=50, ge=1)
    cache_dir: Path = Path(".evalsentry/cache")
    output_dir: Path = Path(".evalsentry/runs")
    call_log: Path = Path(".evalsentry/calls.jsonl")


class ThresholdConfig(_Strict):
    """When a change counts as a regression.

    A suite regresses only when the whole confidence interval of its score change
    lies below ``-min_effect``: the drop must be both larger than the run-to-run
    noise and large enough to matter.
    """

    min_effect: float = Field(default=0.05, gt=0.0, le=1.0)
    confidence: float = Field(default=0.95, gt=0.5, lt=1.0)
    max_cost_increase: float = Field(
        default=0.20, ge=0.0, description="Allowed relative rise in median cost per case."
    )
    max_latency_increase: float = Field(
        default=0.30, ge=0.0, description="Allowed relative rise in median latency per case."
    )
    min_samples: int = Field(
        default=3,
        ge=2,
        description="Scored samples a case needs on both sides to count towards a verdict.",
    )
    bootstrap_samples: int = Field(default=10_000, ge=100)
    seed: int = 0


class SuiteConfig(_Strict):
    """A file of test cases."""

    path: Path


class Config(_Strict):
    """The whole `evalsentry.yaml` file."""

    version: Literal[1] = 1
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    prompts: list[PromptConfig] = Field(min_length=1)
    suites: list[SuiteConfig] = Field(min_length=1)
    run: RunConfig = Field(default_factory=RunConfig)
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)
    baseline: Path = Path("evalsentry.baseline.json")
    root: Path = Field(default=Path("."), exclude=True, description="Directory of the file.")

    @model_validator(mode="after")
    def _unique_prompt_names(self) -> Config:
        names = [p.name for p in self.prompts]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"prompt names must be unique, repeated: {', '.join(dupes)}")
        return self

    def resolve(self, path: Path) -> Path:
        """Return ``path`` resolved against the config file's directory."""
        return path if path.is_absolute() else (self.root / path).resolve()

    def prompt(self, name: str) -> PromptConfig:
        for prompt in self.prompts:
            if prompt.name == name:
                return prompt
        known = ", ".join(p.name for p in self.prompts)
        raise ConfigError(f"unknown prompt {name!r}; the config defines: {known}")


def _apply_env(raw: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    raw = dict(raw)
    provider = dict(raw.get("provider") or {})
    judge = dict(raw.get("judge") or {})
    if name := env.get("EVALSENTRY_PROVIDER"):
        provider["name"] = name
    if model := env.get("EVALSENTRY_MODEL"):
        provider["models"] = [model]
    if judge_model := env.get("EVALSENTRY_JUDGE_MODEL"):
        judge["model"] = judge_model
    if provider:
        raw["provider"] = provider
    if judge:
        raw["judge"] = judge
    return raw


def format_validation_error(err: ValidationError, source: Path) -> str:
    """Turn a Pydantic error into one line per problem, with the field path."""
    lines = [f"{source} is invalid:"]
    for e in err.errors():
        where = ".".join(str(part) for part in e["loc"]) or "(top level)"
        lines.append(f"  - {where}: {e['msg']}")
    return "\n".join(lines)


def read_yaml(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as e:
        raise ConfigError(f"file not found: {path}") from e
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ConfigError(f"{path} is not valid YAML: {e}") from e


def load_config(path: Path | None = None, env: Mapping[str, str] | None = None) -> Config:
    """Load and validate the config file, applying environment overrides."""
    path = (path or Path(DEFAULT_CONFIG_NAME)).resolve()
    raw = read_yaml(path)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    raw = _apply_env(raw, os.environ if env is None else env)
    raw["root"] = path.parent
    try:
        return Config.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(format_validation_error(e, path)) from e
