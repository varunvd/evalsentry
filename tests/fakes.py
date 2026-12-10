"""A scripted provider, so runner tests need no network and no key."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field

from evalsentry.providers.base import (
    CompletionRequest,
    CompletionResponse,
    ProviderError,
    StopReason,
    Usage,
)

Script = Callable[[CompletionRequest, int], "str | ProviderError | tuple[str, StopReason]"]


@dataclass
class FakeProvider:
    """Answers from ``script(request, call_number)``.

    The script returns the answer text, ``(text, stop_reason)``, or a
    ``ProviderError`` to raise. Calls are recorded, and the peak number of calls
    in flight is tracked to test the concurrency limit.
    """

    script: Script
    name: str = "fake"
    delay_s: float = 0.0
    calls: list[CompletionRequest] = field(default_factory=list)
    in_flight: int = 0
    peak_in_flight: int = 0

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        # Number the call when it starts: other calls may start during the await.
        number = len(self.calls)
        self.calls.append(request)
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay_s)
            outcome = self.script(request, number)
        finally:
            self.in_flight -= 1
        if isinstance(outcome, ProviderError):
            raise outcome
        text, stop = outcome if isinstance(outcome, tuple) else (outcome, "end_turn")
        return CompletionResponse(
            text=text,
            stop_reason=stop,
            usage=Usage(input_tokens=1000, output_tokens=200),
            latency_ms=250.0,
            model=request.model,
            request_id=f"req_{len(self.calls)}",
        )
