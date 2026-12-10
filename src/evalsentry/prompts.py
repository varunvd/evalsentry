"""Prompt files, and turning a prompt plus a case input into a request.

A prompt file is Markdown, so it reads well in a pull-request diff. Two HTML
comments, invisible when GitHub renders the file, split it into a system prompt
and a user-message template::

    <!-- system -->
    You triage customer-support tickets ...

    <!-- user -->
    Ticket from {{customer_name}}:
    {{ticket}}

``{{name}}`` placeholders are filled from the case's ``input`` mapping; a string
input is available as ``{{input}}``. A placeholder with no value is an error, so a
renamed input field cannot silently produce an empty prompt.

Without the markers, the whole file is the system prompt and the user message is
the input itself (a string as-is, a mapping as ``key: value`` lines).
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from evalsentry.cases import CaseInput
from evalsentry.errors import ConfigError

_SYSTEM = "<!-- system -->"
_USER = "<!-- user -->"
_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


class Prompt(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    system: str | None
    user_template: str | None

    @classmethod
    def parse(cls, name: str, text: str) -> Prompt:
        if _USER not in text:
            system = text.replace(_SYSTEM, "").strip()
            return cls(name=name, system=system or None, user_template=None)
        head, _, user = text.partition(_USER)
        if _USER in user:
            raise ConfigError(f"prompt {name!r} has more than one {_USER} marker")
        system = head.replace(_SYSTEM, "").strip()
        return cls(name=name, system=system or None, user_template=user.strip())

    @classmethod
    def load(cls, name: str, path: Path) -> Prompt:
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError as e:
            raise ConfigError(f"prompt {name!r}: file not found: {path}") from e
        return cls.parse(name, text)

    def render_user(self, value: CaseInput) -> str:
        variables = {"input": value} if isinstance(value, str) else value
        if self.user_template is None:
            if isinstance(value, str):
                return value
            return "\n".join(f"{k}: {v}" for k, v in value.items())

        def fill(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in variables:
                known = ", ".join(sorted(variables)) or "none"
                raise ConfigError(
                    f"prompt {self.name!r} uses {{{{{key}}}}} but the case input has no "
                    f"{key!r} (it has: {known})"
                )
            return str(variables[key])

        return _PLACEHOLDER.sub(fill, self.user_template)
