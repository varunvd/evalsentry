import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from evalsentry.cache import ResponseCache, cache_key
from evalsentry.gateway import CacheMissError, Call, CallLog, Gateway, RateLimiter
from evalsentry.providers.base import (
    CompletionRequest,
    CompletionResponse,
    Message,
    ProviderError,
    Usage,
)
from evalsentry.providers.pricing import cost_usd
from tests.fakes import FakeProvider


def request(text: str = "hello", **kw: Any) -> CompletionRequest:
    fields: dict[str, Any] = {
        "model": "claude-sonnet-5-5",
        "system": "Be brief.",
        "messages": [Message(role="user", content=text)],
        "max_tokens": 100,
    }
    fields.update(kw)
    return CompletionRequest.model_validate(fields)


def response(text: str = "hi") -> CompletionResponse:
    return CompletionResponse(
        text=text,
        stop_reason="end_turn",
        usage=Usage(input_tokens=10, output_tokens=5),
        latency_ms=100,
        model="claude-sonnet-5-5",
    )


class TestCacheKey:
    def test_stable(self) -> None:
        assert cache_key("anthropic", request(), 0) == cache_key("anthropic", request(), 0)

    @pytest.mark.parametrize(
        "change",
        [
            {"model": "claude-opus-5-5"},
            {"system": "Be thorough."},
            {"messages": [Message(role="user", content="hello!")]},
            {"max_tokens": 101},
            {"effort": "low"},
        ],
    )
    def test_every_input_changes_the_key(self, change: dict[str, Any]) -> None:
        assert cache_key("anthropic", request(), 0) != cache_key("anthropic", request(**change), 0)

    def test_sample_and_provider_change_the_key(self) -> None:
        base = cache_key("anthropic", request(), 0)
        assert base != cache_key("anthropic", request(), 1)
        assert base != cache_key("other", request(), 0)


class TestResponseCache:
    def test_round_trip(self, tmp_path: Path) -> None:
        cache = ResponseCache(tmp_path)
        key = cache_key("anthropic", request(), 0)
        assert cache.get(key) is None
        path = cache.put(key, "anthropic", 0, request(), response("cached"))
        assert path.parent.name == key[:2]
        got = cache.get(key)
        assert got is not None
        assert got.text == "cached"

    def test_entry_is_readable_json(self, tmp_path: Path) -> None:
        cache = ResponseCache(tmp_path)
        key = cache_key("anthropic", request(), 0)
        data = json.loads(cache.put(key, "anthropic", 0, request(), response()).read_text())
        assert data["request"]["system"] == "Be brief."
        assert data["response"]["text"] == "hi"

    def test_corrupt_entry_is_a_miss(self, tmp_path: Path) -> None:
        cache = ResponseCache(tmp_path)
        key = cache_key("anthropic", request(), 0)
        cache.put(key, "anthropic", 0, request(), response())
        cache.path_for(key).write_text("{not json")
        assert cache.get(key) is None

    def test_no_temp_files_left(self, tmp_path: Path) -> None:
        cache = ResponseCache(tmp_path)
        key = cache_key("anthropic", request(), 0)
        cache.put(key, "anthropic", 0, request(), response())
        assert [p.name for p in cache.path_for(key).parent.iterdir()] == [f"{key}.json"]


class TestRateLimiter:
    def test_spaces_calls(self) -> None:
        now = [0.0]
        slept: list[float] = []

        async def sleep(seconds: float) -> None:
            slept.append(seconds)

        limiter = RateLimiter(60, clock=lambda: now[0], sleep=sleep)

        async def three() -> None:
            for _ in range(3):
                await limiter.acquire()

        asyncio.run(three())
        assert slept == [1.0, 2.0]

    def test_no_wait_when_calls_are_already_spaced(self) -> None:
        now = [0.0]
        slept: list[float] = []

        async def sleep(seconds: float) -> None:
            slept.append(seconds)

        limiter = RateLimiter(60, clock=lambda: now[0], sleep=sleep)

        async def spaced() -> None:
            await limiter.acquire()
            now[0] = 5.0
            await limiter.acquire()

        asyncio.run(spaced())
        assert slept == []


def gateway(
    tmp_path: Path, provider: FakeProvider, *, offline: bool = False, concurrency: int = 8
) -> Gateway:
    return Gateway(
        provider=provider,
        cache=ResponseCache(tmp_path / "cache"),
        limiter=RateLimiter(100_000),
        log=CallLog(tmp_path / "calls.jsonl"),
        offline=offline,
        concurrency=concurrency,
    )


def call(gw: Gateway, req: CompletionRequest, sample: int = 0) -> Call:
    return asyncio.run(gw.complete(req, sample=sample, purpose="target", case_id="c1", prompt="v1"))


class TestGateway:
    def test_second_call_is_served_from_cache(self, tmp_path: Path) -> None:
        provider = FakeProvider(lambda r, n: f"answer {n}")
        gw = gateway(tmp_path, provider)
        first = call(gw, request())
        second = call(gw, request())
        assert not first.cached
        assert second.cached
        assert second.response.text == "answer 0"
        assert len(provider.calls) == 1
        assert gw.stats.calls == 2
        assert gw.stats.cache_hits == 1

    def test_spend_counts_only_real_calls(self, tmp_path: Path) -> None:
        gw = gateway(tmp_path, FakeProvider(lambda r, n: "x"))
        call(gw, request())
        call(gw, request())
        expected = cost_usd("claude-sonnet-5-5", Usage(input_tokens=1000, output_tokens=200))
        assert gw.stats.spent_usd == pytest.approx(expected)

    def test_offline_miss_raises_and_does_not_call(self, tmp_path: Path) -> None:
        provider = FakeProvider(lambda r, n: "x")
        gw = gateway(tmp_path, provider, offline=True)
        with pytest.raises(CacheMissError, match="sample 0"):
            call(gw, request())
        assert provider.calls == []

    def test_offline_replays_recorded_answers(self, tmp_path: Path) -> None:
        call(gateway(tmp_path, FakeProvider(lambda r, n: "recorded")), request())
        replay = gateway(tmp_path, FakeProvider(lambda r, n: "fresh"), offline=True)
        assert call(replay, request()).response.text == "recorded"

    def test_call_log(self, tmp_path: Path) -> None:
        gw = gateway(tmp_path, FakeProvider(lambda r, n: "x"))
        call(gw, request())
        call(gw, request())
        lines = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]
        assert [x["cache_hit"] for x in lines] == [False, True]
        assert lines[0]["input_tokens"] == 1000
        assert lines[0]["cost_usd"] > 0
        assert lines[0]["latency_ms"] == 250.0
        assert lines[0]["case_id"] == "c1"

    def test_failures_are_logged_and_not_cached(self, tmp_path: Path) -> None:
        provider = FakeProvider(lambda r, n: ProviderError("boom", transient=True))
        gw = gateway(tmp_path, provider)
        with pytest.raises(ProviderError):
            call(gw, request())
        line = json.loads((tmp_path / "calls.jsonl").read_text())
        assert line["error"] == "boom"
        assert not (tmp_path / "cache").exists() or not any((tmp_path / "cache").rglob("*.json"))

    def test_concurrency_limit(self, tmp_path: Path) -> None:
        provider = FakeProvider(lambda r, n: "x", delay_s=0.01)
        gw = gateway(tmp_path, provider, concurrency=3)

        async def many() -> None:
            await asyncio.gather(
                *(
                    gw.complete(request(), sample=i, purpose="target", case_id="c", prompt="p")
                    for i in range(12)
                )
            )

        asyncio.run(many())
        assert len(provider.calls) == 12
        assert provider.peak_in_flight == 3


def test_pricing() -> None:
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000, cache_read_tokens=1_000_000)
    assert cost_usd("claude-sonnet-5-5", usage) == pytest.approx(2.0 + 10.0 + 0.10)
    assert cost_usd("claude-sonnet-5-5", Usage(cache_write_tokens=1_000_000)) == 2.5
    assert cost_usd("unknown-model", usage) is None
