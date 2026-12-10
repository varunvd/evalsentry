"""Every model call goes through here: cache, rate limit, concurrency, and the call log.

The runner and the judge never talk to a provider directly. The gateway checks
the cache first; on a miss it waits for the rate limiter and a concurrency slot,
calls the provider, stores the answer and logs the call. In offline mode a miss
is an error instead of an API call, which is how CI replays a recorded run.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from evalsentry.cache import ResponseCache, cache_key
from evalsentry.errors import EvalsentryError
from evalsentry.providers.base import CompletionRequest, CompletionResponse, Provider
from evalsentry.providers.pricing import cost_usd

Purpose = Literal["target", "judge"]


class CacheMissError(EvalsentryError):
    """Offline mode found no recorded response for a call."""


class RateLimiter:
    """Spaces calls evenly so no more than ``per_minute`` start in any minute."""

    def __init__(
        self,
        per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.interval = 60.0 / per_minute
        self._clock = clock
        self._sleep = sleep
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            await self._sleep(start - now)


class CallRecord(BaseModel):
    """One line of the call log."""

    at: datetime
    purpose: Purpose
    case_id: str
    prompt: str
    sample: int
    provider: str
    model: str
    cache_hit: bool
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    latency_ms: float | None = None
    stop_reason: str | None = None
    request_id: str | None = None
    error: str | None = None


class CallLog:
    """Appends one JSON line per model call, cache hits included."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: CallRecord) -> None:
        if self.path is None:
            return
        with self.path.open("a", encoding="utf-8") as f:
            f.write(record.model_dump_json() + "\n")


@dataclass
class CallStats:
    calls: int = 0
    cache_hits: int = 0
    spent_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0


@dataclass(frozen=True)
class Call:
    response: CompletionResponse
    cost_usd: float | None
    cached: bool


@dataclass
class Gateway:
    provider: Provider
    cache: ResponseCache
    limiter: RateLimiter
    concurrency: int = 8
    offline: bool = False
    log: CallLog = field(default_factory=lambda: CallLog(None))
    stats: CallStats = field(default_factory=CallStats)

    def __post_init__(self) -> None:
        self._slots = asyncio.Semaphore(self.concurrency)

    async def complete(
        self,
        request: CompletionRequest,
        *,
        sample: int,
        purpose: Purpose,
        case_id: str,
        prompt: str,
    ) -> Call:
        key = cache_key(self.provider.name, request, sample)
        record = CallRecord(
            at=datetime.now(UTC),
            purpose=purpose,
            case_id=case_id,
            prompt=prompt,
            sample=sample,
            provider=self.provider.name,
            model=request.model,
            cache_hit=False,
        )
        self.stats.calls += 1

        cached = self.cache.get(key)
        if cached is not None:
            self.stats.cache_hits += 1
            cost = cost_usd(request.model, cached.usage)
            self.log.write(self._finish(record, cached, cost, cache_hit=True))
            return Call(cached, cost, cached=True)

        if self.offline:
            message = (
                f"no recorded response for {purpose} call: case {case_id!r}, prompt {prompt!r}, "
                f"model {request.model!r}, sample {sample}. Run without --offline to record it."
            )
            self.log.write(record.model_copy(update={"error": "cache miss (offline)"}))
            raise CacheMissError(message)

        await self.limiter.acquire()
        try:
            async with self._slots:
                response = await self.provider.complete(request)
        except EvalsentryError as e:
            self.log.write(record.model_copy(update={"error": str(e)}))
            raise
        self.cache.put(key, self.provider.name, sample, request, response)
        cost = cost_usd(request.model, response.usage)
        self.stats.spent_usd += cost or 0.0
        self.stats.tokens_in += response.usage.input_tokens
        self.stats.tokens_out += response.usage.output_tokens
        self.log.write(self._finish(record, response, cost, cache_hit=False))
        return Call(response, cost, cached=False)

    @staticmethod
    def _finish(
        record: CallRecord, response: CompletionResponse, cost: float | None, *, cache_hit: bool
    ) -> CallRecord:
        return record.model_copy(
            update={
                "cache_hit": cache_hit,
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "cost_usd": cost,
                "latency_ms": response.latency_ms,
                "stop_reason": response.stop_reason,
                "request_id": response.request_id,
            }
        )
