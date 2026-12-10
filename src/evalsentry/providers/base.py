"""The interface every LLM provider implements.

A provider turns a :class:`CompletionRequest` into a :class:`CompletionResponse`.
Requests and responses are plain data so they can be hashed for the cache and
written to disk; nothing provider-specific leaks out of the provider module.
"""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from evalsentry.errors import EvalsentryError


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["user", "assistant"]
    content: str


class CompletionRequest(BaseModel):
    """Everything that determines a model's answer. The cache key is built from it."""

    model_config = ConfigDict(frozen=True)

    model: str
    system: str | None = None
    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(gt=0)
    effort: str | None = None
    output_schema: dict[str, Any] | None = Field(
        default=None, description="JSON Schema the answer must follow (structured output)."
    )


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


StopReason = Literal["end_turn", "max_tokens", "refusal", "stop_sequence", "other"]


class CompletionResponse(BaseModel):
    """What came back, with what it cost and how long it took."""

    model_config = ConfigDict(frozen=True)

    text: str
    stop_reason: StopReason
    usage: Usage
    latency_ms: float = Field(ge=0)
    model: str
    request_id: str | None = None
    detail: str | None = Field(default=None, description="E.g. the refusal explanation.")


class ProviderError(EvalsentryError):
    """A call failed for a reason unrelated to the model's answer.

    ``transient`` errors (rate limits, timeouts, server errors that outlast the
    retries) leave a sample unscored; the run is reported as incomplete. Other
    errors (bad credentials, unknown model) stop the run.
    """

    def __init__(self, message: str, *, transient: bool) -> None:
        super().__init__(message)
        self.transient = transient


class Provider(Protocol):
    """An LLM API. Implementations must be safe to call concurrently."""

    name: str

    async def complete(self, request: CompletionRequest) -> CompletionResponse: ...
