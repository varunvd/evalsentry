"""Builds what a command needs from the config: targets, cases and the gateway."""

from __future__ import annotations

from collections.abc import Sequence

from evalsentry.cache import ResponseCache
from evalsentry.cases import Case, Suite
from evalsentry.config import Config
from evalsentry.errors import ConfigError
from evalsentry.gateway import CallLog, Gateway, RateLimiter
from evalsentry.providers import create_provider
from evalsentry.runner import Target, load_target


def make_gateway(cfg: Config, *, provider_name: str, offline: bool) -> Gateway:
    provider = create_provider(
        provider_name, max_retries=cfg.provider.max_retries, timeout_s=cfg.provider.timeout_s
    )
    return Gateway(
        provider=provider,
        cache=ResponseCache(cfg.resolve(cfg.run.cache_dir)),
        limiter=RateLimiter(cfg.run.requests_per_minute),
        concurrency=cfg.run.concurrency,
        offline=offline,
        log=CallLog(cfg.resolve(cfg.run.call_log)),
    )


def make_judge_gateway(cfg: Config, target: Gateway, *, offline: bool) -> Gateway:
    """The judge shares the target's gateway when both use the same provider."""
    if cfg.judge.provider == target.provider.name:
        return target
    return make_gateway(cfg, provider_name=cfg.judge.provider, offline=offline)


def select_targets(
    cfg: Config, prompts: Sequence[str] = (), models: Sequence[str] = ()
) -> list[Target]:
    """The run matrix: chosen prompts × chosen models (all from the config by default)."""
    chosen_prompts = [cfg.prompt(name) for name in prompts] if prompts else cfg.prompts
    chosen_models = list(models) or cfg.provider.models
    return [
        load_target(p.name, cfg.resolve(p.path), model)
        for p in chosen_prompts
        for model in chosen_models
    ]


def select_cases(
    suites: list[Suite], suite_names: Sequence[str] = (), case_ids: Sequence[str] = ()
) -> list[Case]:
    known_suites = {s.name for s in suites}
    if unknown := sorted(set(suite_names) - known_suites):
        raise ConfigError(
            f"unknown suite(s): {', '.join(unknown)}; known: {', '.join(sorted(known_suites))}"
        )
    cases = [c for s in suites if not suite_names or s.name in suite_names for c in s.cases]
    if case_ids:
        known_ids = {c.id for c in cases}
        if unknown := sorted(set(case_ids) - known_ids):
            raise ConfigError(f"unknown case id(s): {', '.join(unknown)}")
        cases = [c for c in cases if c.id in case_ids]
    if not cases:
        raise ConfigError("no cases selected")
    return cases
