"""The Anthropic provider's mapping, against a stub client: no network, no key."""

import asyncio
from typing import Any

from anthropic.types import Message as SdkMessage

from evalsentry.providers.anthropic import AnthropicProvider
from evalsentry.providers.base import CompletionRequest, Message


class StubMessages:
    def __init__(self, reply: SdkMessage) -> None:
        self.reply = reply
        self.kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> SdkMessage:
        self.kwargs = kwargs
        return self.reply


class StubClient:
    def __init__(self, reply: SdkMessage) -> None:
        self.messages = StubMessages(reply)


def sdk_message(**overrides: Any) -> SdkMessage:
    data: dict[str, Any] = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": '{"category": '},
            {"type": "text", "text": '"refund"}'},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 120,
            "output_tokens": 40,
            "cache_read_input_tokens": 10,
            "cache_creation_input_tokens": None,
        },
    }
    data.update(overrides)
    return SdkMessage.model_validate(data)


def complete(reply: SdkMessage, **request: Any) -> tuple[Any, dict[str, Any]]:
    provider = AnthropicProvider()
    stub = StubClient(reply)
    provider._client = stub  # type: ignore[assignment]
    req = CompletionRequest(
        model="claude-sonnet-5-5",
        messages=[Message(role="user", content="hi")],
        max_tokens=300,
        **request,
    )
    return asyncio.run(provider.complete(req)), stub.messages.kwargs


def test_maps_text_usage_and_stop_reason() -> None:
    response, kwargs = complete(sdk_message(), system="Triage.", effort="low")
    assert response.text == '{"category": "refund"}'
    assert response.stop_reason == "end_turn"
    assert response.usage.input_tokens == 120
    assert response.usage.cache_read_tokens == 10
    assert response.usage.cache_write_tokens == 0
    assert response.latency_ms >= 0
    assert kwargs["system"] == "Triage."
    assert kwargs["output_config"] == {"effort": "low"}
    assert kwargs["messages"] == [{"role": "user", "content": "hi"}]
    assert "temperature" not in kwargs


def test_optional_settings_are_omitted() -> None:
    _, kwargs = complete(sdk_message())
    assert "system" not in kwargs
    assert "output_config" not in kwargs


def test_unknown_stop_reason_maps_to_other() -> None:
    response, _ = complete(sdk_message(stop_reason="pause_turn"))
    assert response.stop_reason == "other"
