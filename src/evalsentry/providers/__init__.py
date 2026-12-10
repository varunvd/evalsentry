"""LLM providers behind one small interface.

Adding a provider (OpenAI, Gemini, a local server) means writing a class with a
``name`` and an async ``complete`` method, and registering a factory here.
"""

from __future__ import annotations

from collections.abc import Callable

from evalsentry.errors import ConfigError
from evalsentry.providers.base import (
    CompletionRequest,
    CompletionResponse,
    Message,
    Provider,
    ProviderError,
    Usage,
)

__all__ = [
    "CompletionRequest",
    "CompletionResponse",
    "Message",
    "Provider",
    "ProviderError",
    "Usage",
    "create_provider",
    "register_provider",
]

ProviderFactory = Callable[[int, float], Provider]


def _anthropic(max_retries: int, timeout_s: float) -> Provider:
    # Imported on use, so other providers do not pay for loading the Anthropic SDK.
    from evalsentry.providers.anthropic import AnthropicProvider  # noqa: PLC0415

    return AnthropicProvider(max_retries=max_retries, timeout_s=timeout_s)


def _claude_code(max_retries: int, timeout_s: float) -> Provider:
    from evalsentry.providers.claude_code import ClaudeCodeProvider  # noqa: PLC0415

    return ClaudeCodeProvider(max_retries=max_retries, timeout_s=max(timeout_s, 300.0))


_FACTORIES: dict[str, ProviderFactory] = {"anthropic": _anthropic, "claude-code": _claude_code}


def register_provider(name: str, factory: ProviderFactory) -> None:
    _FACTORIES[name] = factory


def create_provider(name: str, *, max_retries: int = 3, timeout_s: float = 120.0) -> Provider:
    try:
        factory = _FACTORIES[name]
    except KeyError:
        known = ", ".join(sorted(_FACTORIES))
        raise ConfigError(f"unknown provider {name!r}; available: {known}") from None
    return factory(max_retries, timeout_s)
