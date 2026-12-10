"""Runs the matrix: every prompt version × model × case × sample.

All samples are scheduled at once; the gateway's rate limiter and concurrency
limit decide how fast real calls go out, and cache hits return immediately.
A transient failure (an outage, or a cache miss in offline mode) leaves that one
sample unscored and the run marked incomplete. Any other failure, such as bad
credentials or an unknown model, stops the run straight away.
"""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from evalsentry import __version__
from evalsentry.cases import Case
from evalsentry.errors import EvalsentryError
from evalsentry.gateway import CacheMissError, CallStats, Gateway
from evalsentry.prompts import Prompt
from evalsentry.providers.base import CompletionRequest, Message, ProviderError
from evalsentry.results import CaseResult, RunResult, RunTotals, SampleResult, Variant
from evalsentry.scorers import Observation
from evalsentry.scoring import JudgeFn, aggregate, score_sample, stop_reason_failure

ProgressFn = Callable[[int, int], None]


@dataclass(frozen=True)
class Target:
    """A matrix cell ready to run: a loaded prompt and a model."""

    prompt: Prompt
    model: str
    prompt_sha: str

    @property
    def variant(self) -> Variant:
        return Variant(prompt=self.prompt.name, model=self.model, prompt_sha=self.prompt_sha)


def load_target(name: str, path: Path, model: str) -> Target:
    prompt = Prompt.load(name, path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return Target(prompt=prompt, model=model, prompt_sha=sha)


@dataclass(frozen=True)
class RunSettings:
    repeats: int
    max_tokens: int
    effort: str | None = None


def build_request(target: Target, case: Case, settings: RunSettings) -> CompletionRequest:
    return CompletionRequest(
        model=target.model,
        system=target.prompt.system,
        messages=[Message(role="user", content=target.prompt.render_user(case.input))],
        max_tokens=settings.max_tokens,
        effort=settings.effort,
    )


async def run_sample(
    gateway: Gateway,
    target: Target,
    case: Case,
    request: CompletionRequest,
    sample: int,
    judge: JudgeFn | None,
) -> SampleResult:
    try:
        call = await gateway.complete(
            request, sample=sample, purpose="target", case_id=case.id, prompt=target.prompt.name
        )
    except CacheMissError as e:
        return SampleResult(sample=sample, error=str(e))
    except ProviderError as e:
        if not e.transient:
            raise
        return SampleResult(sample=sample, error=str(e))

    response = call.response
    obs = Observation(output=response.text, cost_usd=call.cost_usd, latency_ms=response.latency_ms)
    try:
        scores = await score_sample(case, obs, judge)
    except (CacheMissError, ProviderError) as e:
        if isinstance(e, ProviderError) and not e.transient:
            raise
        return SampleResult(
            sample=sample,
            output=response.text,
            stop_reason=response.stop_reason,
            error=f"judge call failed: {e}",
            cost_usd=call.cost_usd,
            latency_ms=response.latency_ms,
            cached=call.cached,
        )
    if (failure := stop_reason_failure(response.stop_reason, response.detail)) is not None:
        scores.insert(0, failure)
    score, passed = aggregate(scores)
    judge_costs = [r.cost_usd for r in scores if r.cost_usd is not None]
    return SampleResult(
        sample=sample,
        output=response.text,
        stop_reason=response.stop_reason,
        scores=scores,
        score=score,
        passed=passed,
        cost_usd=call.cost_usd,
        judge_cost_usd=sum(judge_costs) if judge_costs else None,
        latency_ms=response.latency_ms,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        cached=call.cached,
    )


def _git_commit(cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


async def run_matrix(
    *,
    targets: list[Target],
    cases: list[Case],
    settings: RunSettings,
    gateway: Gateway,
    judge: JudgeFn | None = None,
    judge_model: str | None = None,
    judge_gateway: Gateway | None = None,
    progress: ProgressFn | None = None,
    root: Path | None = None,
) -> RunResult:
    jobs = [(t, c, s) for t in targets for c in cases for s in range(settings.repeats)]
    total = len(jobs)
    done = 0
    requests = {(t.variant, c.id): build_request(t, c, settings) for t in targets for c in cases}

    async def one(target: Target, case: Case, sample: int) -> SampleResult:
        nonlocal done
        result = await run_sample(
            gateway, target, case, requests[(target.variant, case.id)], sample, judge
        )
        done += 1
        if progress is not None:
            progress(done, total)
        return result

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one(t, c, s)) for t, c, s in jobs]
    except* EvalsentryError as group_error:
        # A fatal error cancels the other calls; report the first one plainly.
        raise group_error.exceptions[0] from None
    samples = iter(task.result() for task in tasks)

    case_results: list[CaseResult] = []
    for target in targets:
        for case in cases:
            case_results.append(
                CaseResult(
                    case_id=case.id,
                    suite=case.suite,
                    prompt=target.prompt.name,
                    model=target.model,
                    description=case.description,
                    input=case.input,
                    expected=case.expected,
                    samples=[next(samples) for _ in range(settings.repeats)],
                )
            )

    gateways = [gateway] if judge_gateway in (None, gateway) else [gateway, judge_gateway]
    stats = CallStats(
        calls=sum(g.stats.calls for g in gateways if g is not None),
        cache_hits=sum(g.stats.cache_hits for g in gateways if g is not None),
        spent_usd=sum(g.stats.spent_usd for g in gateways if g is not None),
    )
    return RunResult(
        run_id=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6],
        created_at=datetime.now(UTC),
        evalsentry_version=__version__,
        git_commit=_git_commit(root) if root else None,
        provider=gateway.provider.name,
        judge_model=judge_model,
        repeats=settings.repeats,
        variants=[t.variant for t in targets],
        cases=case_results,
        totals=RunTotals(
            calls=stats.calls,
            cache_hits=stats.cache_hits,
            spent_usd=round(stats.spent_usd, 6),
            errors=sum(c.errors for c in case_results),
        ),
    )
