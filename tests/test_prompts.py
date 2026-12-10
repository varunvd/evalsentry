import pytest

from evalsentry.errors import ConfigError
from evalsentry.prompts import Prompt

TEMPLATE = """
<!-- system -->
You triage support tickets.

<!-- user -->
Customer: {{ customer }}
Ticket: {{ticket}}
"""


def test_split_and_render() -> None:
    prompt = Prompt.parse("v1", TEMPLATE)
    assert prompt.system == "You triage support tickets."
    rendered = prompt.render_user({"customer": "Ana", "ticket": "Where is my parcel?"})
    assert rendered == "Customer: Ana\nTicket: Where is my parcel?"


def test_missing_variable_is_an_error() -> None:
    prompt = Prompt.parse("v1", TEMPLATE)
    with pytest.raises(ConfigError, match=r"uses \{\{customer\}\}.*it has: ticket"):
        prompt.render_user({"ticket": "x"})


def test_string_input_is_available_as_input() -> None:
    prompt = Prompt.parse("v1", "<!-- system -->\nS\n<!-- user -->\nQ: {{input}}")
    assert prompt.render_user("why?") == "Q: why?"


def test_no_markers_means_system_only() -> None:
    prompt = Prompt.parse("v1", "You are terse.\n")
    assert prompt.system == "You are terse."
    assert prompt.render_user("hi") == "hi"
    assert prompt.render_user({"a": 1, "b": "two"}) == "a: 1\nb: two"


def test_user_only() -> None:
    prompt = Prompt.parse("v1", "<!-- user -->\n{{input}}")
    assert prompt.system is None


def test_two_user_markers_rejected() -> None:
    with pytest.raises(ConfigError, match="more than one"):
        Prompt.parse("v1", "<!-- user -->a<!-- user -->b")
