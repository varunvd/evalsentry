"""A content-addressed cache of model responses.

The key is a SHA-256 hash of everything that determines the answer: provider,
model, system prompt, messages, settings, and the sample number. Including the
sample number matters: five repeats of a case are five independent samples,
not one sample replayed five times, so the noise estimate stays honest.

Prompt *names* are not part of the key. Renaming a prompt version, or moving a
case to another suite, reuses the cached answers; changing one character of the
prompt text does not.

Each entry is a small JSON file, sharded by the first two hex digits of the key.
Files diff cleanly and can be committed, which is how the demo and CI replay a
recorded run with no API key.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ValidationError

from evalsentry.providers.base import CompletionRequest, CompletionResponse

CACHE_FORMAT = 1


class CacheEntry(BaseModel):
    format: int = CACHE_FORMAT
    key: str
    provider: str
    sample: int
    request: CompletionRequest
    response: CompletionResponse
    recorded_at: datetime


def cache_key(provider: str, request: CompletionRequest, sample: int) -> str:
    payload = {
        "format": CACHE_FORMAT,
        "provider": provider,
        "sample": sample,
        # Unset optional fields are left out, so adding a new optional setting
        # to the request model does not invalidate every recorded response.
        "request": request.model_dump(mode="json", exclude_none=True),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def path_for(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> CompletionResponse | None:
        path = self.path_for(key)
        try:
            entry = CacheEntry.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return None
        except ValidationError:
            # A corrupt or outdated entry is treated as a miss and overwritten later.
            return None
        return entry.response if entry.key == key else None

    def put(
        self,
        key: str,
        provider: str,
        sample: int,
        request: CompletionRequest,
        response: CompletionResponse,
    ) -> Path:
        entry = CacheEntry(
            key=key,
            provider=provider,
            sample=sample,
            request=request,
            response=response,
            recorded_at=datetime.now(UTC),
        )
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary file and rename, so a crash never leaves half a file.
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(entry.model_dump_json(indent=2))
                f.write("\n")
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return path
