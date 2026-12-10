"""Claude, through the Claude Code command line (``claude -p``).

This lets someone with a Claude subscription run evals against their plan's
usage limits instead of paying for API calls. Each call starts ``claude`` in
non-interactive mode with:

- the prompt's system prompt *replacing* Claude Code's own (``--system-prompt``),
- no tools, no MCP servers, no CLAUDE.md, hooks or plugins (``--tools ""``,
  ``--strict-mcp-config``, ``--safe-mode``), run from an empty directory,
- no saved session (``--no-session-persistence``).

So the model sees the same system prompt and message an API call would send.
It is still not a bare API call: Claude Code chooses some request settings
itself. That is why responses are cached under this provider's own name and
never replace recordings made with the ``anthropic`` provider.

``ANTHROPIC_API_KEY`` and ``ANTHROPIC_AUTH_TOKEN`` are removed from the child
process's environment, so a key set in the shell can never turn subscription
usage into a billed API call. Cost is computed from the reported token counts at
API prices: what the same calls would cost on the API, not what was charged.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from evalsentry.providers.base import (
    CompletionRequest,
    CompletionResponse,
    ProviderError,
    StopReason,
    Usage,
)

EXECUTABLE_ENV = "EVALSENTRY_CLAUDE_BIN"
_STRIPPED_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
_STOP_REASONS: dict[str | None, StopReason] = {
    "end_turn": "end_turn",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
    "stop_sequence": "stop_sequence",
}
_FATAL_HINTS = (
    "authenticate",
    "not logged in",
    "login",
    "invalid api key",
    "model",
    "not found",
    "permission",
)
_TRANSIENT_HINTS = ("rate limit", "overloaded", "timeout", "timed out", "529", "503", "500")
AUTH_HELP = "sign the Claude Code CLI in: run `claude auth login` in a terminal"


async def _run(
    argv: list[str], stdin: str, env: Mapping[str, str], cwd: str, timeout_s: float
) -> tuple[int, str, str]:
    """Run a command and return (exit code, stdout, stderr)."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=dict(env),
        cwd=cwd,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin.encode()), timeout_s)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise
    return proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace")


Runner = Callable[[list[str], str, Mapping[str, str], str, float], Awaitable[tuple[int, str, str]]]


class ClaudeCodeProvider:
    name = "claude-code"

    def __init__(
        self,
        *,
        max_retries: int = 3,
        timeout_s: float = 300.0,
        executable: str | None = None,
        runner: Runner = _run,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._max_retries = max_retries
        self._timeout_s = timeout_s
        self._executable = executable or os.environ.get(EXECUTABLE_ENV, "claude")
        self._runner = runner
        self._sleep = sleep
        self._workdir = tempfile.mkdtemp(prefix="evalsentry-claude-code-")

    def argv(self, request: CompletionRequest) -> list[str]:
        args = [
            self._executable,
            "-p",
            "--output-format",
            "json",
            "--model",
            request.model,
            "--system-prompt",
            request.system or "",
            "--tools",
            "",
            "--strict-mcp-config",
            "--safe-mode",
            "--no-session-persistence",
        ]
        if request.effort:
            args += ["--effort", request.effort]
        if request.output_schema:
            args += ["--json-schema", json.dumps(request.output_schema)]
        return args

    def env(self, request: CompletionRequest) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in _STRIPPED_ENV}
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(request.max_tokens)
        return env

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        if len(request.messages) != 1 or request.messages[0].role != "user":
            raise ProviderError(
                "the claude-code provider supports a single user message per request",
                transient=False,
            )
        attempt = 0
        while True:
            try:
                return await self._once(request)
            except ProviderError as e:
                if not e.transient or attempt >= self._max_retries:
                    raise
            attempt += 1
            await self._sleep(min(2.0**attempt, 30.0))

    async def _once(self, request: CompletionRequest) -> CompletionResponse:
        start = time.perf_counter()
        try:
            code, out, err = await self._runner(
                self.argv(request),
                request.messages[0].content,
                self.env(request),
                self._workdir,
                self._timeout_s,
            )
        except FileNotFoundError:
            raise ProviderError(
                f"{self._executable!r} not found; install Claude Code or set {EXECUTABLE_ENV}",
                transient=False,
            ) from None
        except TimeoutError:
            raise ProviderError(
                f"claude did not answer within {self._timeout_s:.0f}s", transient=True
            ) from None
        wall_ms = (time.perf_counter() - start) * 1000
        payload = _parse(out)
        if payload is None:
            detail = (err or out).strip()[:300] or f"exit code {code}"
            raise ProviderError(f"claude-code: unreadable output: {detail}", transient=True)
        if payload.get("is_error") or payload.get("subtype") != "success":
            raise _error(payload, err)
        return _response(payload, request, wall_ms)


def _parse(out: str) -> dict[str, Any] | None:
    for line in reversed(out.strip().splitlines()):
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and data.get("type") == "result":
            return data
    return None


def _error(payload: dict[str, Any], stderr: str) -> ProviderError:
    message = str(payload.get("result") or stderr.strip() or payload.get("subtype"))
    lower = message.lower()
    status = payload.get("api_error_status")
    if status in (429, 500, 502, 503, 529) or any(h in lower for h in _TRANSIENT_HINTS):
        return ProviderError(f"claude-code: {message}", transient=True)
    if any(h in lower for h in _FATAL_HINTS):
        hint = f" ({AUTH_HELP})" if "auth" in lower or "login" in lower else ""
        return ProviderError(f"claude-code: {message}{hint}", transient=False)
    return ProviderError(f"claude-code: {message}", transient=True)


def _response(
    payload: dict[str, Any], request: CompletionRequest, wall_ms: float
) -> CompletionResponse:
    structured = payload.get("structured_output")
    if request.output_schema and structured is not None:
        text = json.dumps(structured, ensure_ascii=False)
    else:
        text = str(payload.get("result") or "")
    usage = payload.get("usage") or {}
    models = list((payload.get("modelUsage") or {}).keys())
    model = models[0] if len(models) == 1 else request.model
    if models and request.model not in models and len(models) == 1:
        raise ProviderError(
            f"claude-code answered with {models[0]}, not {request.model}", transient=False
        )
    api_ms = payload.get("duration_api_ms")
    return CompletionResponse(
        text=text,
        stop_reason=_STOP_REASONS.get(payload.get("stop_reason"), "other"),
        usage=Usage(
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            cache_read_tokens=int(usage.get("cache_read_input_tokens") or 0),
            cache_write_tokens=int(usage.get("cache_creation_input_tokens") or 0),
        ),
        latency_ms=float(api_ms) if isinstance(api_ms, int | float) and api_ms > 0 else wall_ms,
        model=model,
        request_id=payload.get("session_id"),
    )
