import asyncio
import functools
import json
from collections.abc import Callable, Coroutine, Mapping
from typing import Any

import pytest

from evalsentry.providers import CompletionRequest, Message, ProviderError, create_provider
from evalsentry.providers.claude_code import ClaudeCodeProvider

REQ = CompletionRequest(
    model="claude-sonnet-5-5",
    system="You triage tickets.",
    messages=[Message(role="user", content="My invoice is wrong")],
    max_tokens=2048,
    effort="low",
)


def sync(fn: Callable[..., Coroutine[Any, Any, None]]) -> Callable[..., None]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        asyncio.run(fn(*args, **kwargs))

    return wrapper


def result(**overrides: Any) -> str:
    payload: dict[str, Any] = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": '{"category": "billing"}',
        "stop_reason": "end_turn",
        "duration_api_ms": 2300,
        "session_id": "sess-1",
        "usage": {
            "input_tokens": 700,
            "output_tokens": 150,
            "cache_read_input_tokens": 10,
            "cache_creation_input_tokens": 5,
        },
        "modelUsage": {"claude-sonnet-5-5": {}},
    }
    payload.update(overrides)
    return json.dumps(payload)


class Stub:
    def __init__(self, *outputs: str | BaseException, code: int = 0) -> None:
        self.outputs = list(outputs)
        self.code = code
        self.calls: list[tuple[list[str], str, Mapping[str, str], str]] = []

    async def __call__(
        self, argv: list[str], stdin: str, env: Mapping[str, str], cwd: str, timeout_s: float
    ) -> tuple[int, str, str]:
        self.calls.append((argv, stdin, env, cwd))
        out = self.outputs.pop(0)
        if isinstance(out, BaseException):
            raise out
        return self.code, out, ""


async def no_sleep(_: float) -> None:
    return None


def provider(stub: Stub, retries: int = 2) -> ClaudeCodeProvider:
    return ClaudeCodeProvider(max_retries=retries, runner=stub, sleep=no_sleep, executable="claude")


@sync
async def test_success_maps_text_usage_and_latency() -> None:
    stub = Stub(result())
    resp = await provider(stub).complete(REQ)
    assert resp.text == '{"category": "billing"}'
    assert resp.stop_reason == "end_turn"
    assert resp.usage.input_tokens == 700
    assert resp.usage.output_tokens == 150
    assert resp.usage.cache_read_tokens == 10
    assert resp.latency_ms == 2300
    assert resp.model == "claude-sonnet-5-5"
    assert resp.request_id == "sess-1"


@sync
async def test_command_line_and_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok-test")
    stub = Stub(result())
    await provider(stub).complete(REQ)
    argv, stdin, env, cwd = stub.calls[0]
    assert argv[:4] == ["claude", "-p", "--output-format", "json"]
    assert argv[argv.index("--system-prompt") + 1] == "You triage tickets."
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5-5"
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--effort") + 1] == "low"
    for flag in ("--safe-mode", "--strict-mcp-config", "--no-session-persistence"):
        assert flag in argv
    assert "--json-schema" not in argv
    assert stdin == "My invoice is wrong"
    # A key in the shell must never turn subscription usage into a billed API call.
    assert "ANTHROPIC_API_KEY" not in env
    assert "ANTHROPIC_AUTH_TOKEN" not in env
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "2048"
    assert "evalsentry-claude-code-" in cwd


@sync
async def test_structured_output() -> None:
    schema = {"type": "object", "properties": {"score": {"type": "integer"}}}
    req = REQ.model_copy(update={"output_schema": schema})
    stub = Stub(result(result="", structured_output={"score": 4}))
    resp = await provider(stub).complete(req)
    assert json.loads(resp.text) == {"score": 4}
    argv = stub.calls[0][0]
    assert json.loads(argv[argv.index("--json-schema") + 1]) == schema


@sync
async def test_auth_error_is_fatal_with_help() -> None:
    stub = Stub(
        result(
            is_error=True,
            result="Failed to authenticate: OAuth session expired and could not be refreshed",
        )
    )
    with pytest.raises(ProviderError) as e:
        await provider(stub).complete(REQ)
    assert not e.value.transient
    assert "claude auth login" in str(e.value)
    assert len(stub.calls) == 1


@sync
async def test_transient_errors_retry_then_succeed() -> None:
    stub = Stub(
        result(is_error=True, result="API Error: overloaded", api_error_status=529),
        TimeoutError(),
        result(),
    )
    resp = await provider(stub, retries=2).complete(REQ)
    assert resp.text == '{"category": "billing"}'
    assert len(stub.calls) == 3


@sync
async def test_transient_errors_give_up() -> None:
    stub = Stub("not json", "still not json")
    with pytest.raises(ProviderError) as e:
        await provider(stub, retries=1).complete(REQ)
    assert e.value.transient


@sync
async def test_missing_executable() -> None:
    stub = Stub(FileNotFoundError())
    with pytest.raises(ProviderError, match="not found"):
        await provider(stub).complete(REQ)


@sync
async def test_other_model_answering_is_fatal() -> None:
    stub = Stub(result(modelUsage={"claude-haiku-5-5": {}}))
    with pytest.raises(ProviderError, match="answered with claude-haiku-5-5"):
        await provider(stub).complete(REQ)


@sync
async def test_max_tokens_and_multi_turn() -> None:
    resp = await provider(Stub(result(stop_reason="max_tokens"))).complete(REQ)
    assert resp.stop_reason == "max_tokens"
    multi = REQ.model_copy(
        update={
            "messages": [
                Message(role="user", content="a"),
                Message(role="assistant", content="b"),
                Message(role="user", content="c"),
            ]
        }
    )
    with pytest.raises(ProviderError, match="single user message"):
        await provider(Stub()).complete(multi)


def test_registered() -> None:
    assert create_provider("claude-code").name == "claude-code"
