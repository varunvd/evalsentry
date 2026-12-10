"""Claude, through the official Anthropic SDK.

Credentials are resolved by the SDK: ``ANTHROPIC_API_KEY``, or a profile from
``ant auth login``. The client is created on first use, so replaying cached
responses never needs credentials.

Refusal fallbacks are deliberately not enabled. A fallback would answer with a
different model inside the same call, and an evaluation must score the model it
says it is scoring; a refusal is recorded and scored as a failed sample instead.
"""

from __future__ import annotations

import time
from typing import Any

import anthropic
from anthropic.types import AssistantMessageParam, MessageParam, UserMessageParam

from evalsentry.providers.base import (
    CompletionRequest,
    CompletionResponse,
    Message,
    ProviderError,
    StopReason,
    Usage,
)

_STOP_REASONS: dict[str | None, StopReason] = {
    "end_turn": "end_turn",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
    "stop_sequence": "stop_sequence",
}


def _to_param(message: Message) -> MessageParam:
    if message.role == "user":
        return UserMessageParam(role="user", content=message.content)
    return AssistantMessageParam(role="assistant", content=message.content)


AUTH_HELP = "run `ant auth login`, or set ANTHROPIC_API_KEY (see .env.example)"


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, *, max_retries: int = 3, timeout_s: float = 120.0) -> None:
        self._max_retries = max_retries
        self._timeout_s = timeout_s
        self._client: anthropic.AsyncAnthropic | None = None

    def _get_client(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(
                max_retries=self._max_retries, timeout=self._timeout_s
            )
        return self._client

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        extra: dict[str, Any] = {}
        if request.system:
            extra["system"] = request.system
        output_config: dict[str, Any] = {}
        if request.effort:
            output_config["effort"] = request.effort
        if request.output_schema:
            output_config["format"] = {"type": "json_schema", "schema": request.output_schema}
        if output_config:
            extra["output_config"] = output_config
        start = time.perf_counter()
        try:
            message = await self._get_client().messages.create(
                model=request.model,
                max_tokens=request.max_tokens,
                messages=[_to_param(m) for m in request.messages],
                **extra,
            )
        except anthropic.AuthenticationError as e:
            raise ProviderError(
                f"Anthropic rejected the credentials: {AUTH_HELP}", transient=False
            ) from e
        except anthropic.PermissionDeniedError as e:
            raise ProviderError(f"permission denied: {e.message}", transient=False) from e
        except anthropic.NotFoundError as e:
            raise ProviderError(
                f"model {request.model!r} not found: {e.message}", transient=False
            ) from e
        except anthropic.BadRequestError as e:
            raise ProviderError(f"request rejected: {e.message}", transient=False) from e
        except anthropic.RateLimitError as e:
            raise ProviderError("rate limited after retries", transient=True) from e
        except anthropic.APIStatusError as e:
            raise ProviderError(f"API error {e.status_code}: {e.message}", transient=True) from e
        except anthropic.APIConnectionError as e:
            raise ProviderError(f"connection error: {e}", transient=True) from e
        except anthropic.AnthropicError as e:
            # Raised before any request when no credentials can be found.
            raise ProviderError(f"{e} ({AUTH_HELP})", transient=False) from e
        latency_ms = (time.perf_counter() - start) * 1000

        text = "".join(block.text for block in message.content if block.type == "text")
        detail = None
        if message.stop_reason == "refusal" and message.stop_details is not None:
            detail = f"{message.stop_details.category}: {message.stop_details.explanation}"
        usage = message.usage
        return CompletionResponse(
            text=text,
            stop_reason=_STOP_REASONS.get(message.stop_reason, "other"),
            usage=Usage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_input_tokens or 0,
                cache_write_tokens=usage.cache_creation_input_tokens or 0,
            ),
            latency_ms=latency_ms,
            model=message.model,
            # Set on responses that came over HTTP; absent on locally built objects.
            request_id=getattr(message, "_request_id", None),
            detail=detail,
        )
