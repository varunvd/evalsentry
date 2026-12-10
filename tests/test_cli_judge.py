"""End to end: a run with a judge, the agreement check, and a gate that honours it."""

import json
import textwrap
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evalsentry.cli import EXIT_REGRESSION, app
from evalsentry.judge import JUDGE_SYSTEM
from evalsentry.providers import _FACTORIES, Provider, register_provider
from evalsentry.providers.base import CompletionRequest
from evalsentry.results import RunResult
from tests.fakes import FakeProvider

runner = CliRunner(env={"COLUMNS": "200"})

CONFIG = """
    version: 1
    provider: {name: fake, models: [m]}
    judge: {provider: fake, model: j, labels: labels.yaml, min_examples: 4}
    prompts:
      - {name: warm, path: warm.md}
      - {name: cold, path: cold.md}
    suites: [{path: suite.yaml}]
    run: {repeats: 3, requests_per_minute: 100000}
    thresholds: {bootstrap_samples: 1000}
"""

SUITE = """
    suite: angry
    rubrics:
      empathy: Acknowledges the customer's frustration.
    cases:
"""
CASE = """
      - id: case-{i}
        input: {{ticket: "Late again, order {i}"}}
        expected: {{category: delay}}
        scorers:
          - {{type: json_match}}
          - {{type: judge, rubric: empathy, field: reply}}
"""

LABELS = """
    examples:
      - {id: l1, rubric: empathy, input: x, output: "So sorry about that.", label: %s}
      - {id: l2, rubric: empathy, input: x, output: "Sorry, fixing it now.", label: %s}
      - {id: l3, rubric: empathy, input: x, output: "Refund processed.", label: %s}
      - {id: l4, rubric: empathy, input: x, output: "See the FAQ.", label: %s}
"""


def fake(request: CompletionRequest, n: int) -> str:
    if request.system == JUDGE_SYSTEM:
        body = request.messages[0].content.split("<answer>")[1]
        return json.dumps({"reasoning": "r", "score": 5 if "orry" in body else 1})
    warm = "warm" in (request.system or "")
    reply = "So sorry, it ships today." if warm else "It ships today."
    return json.dumps({"category": "delay", "reply": reply})


def make_project(tmp_path: Path, labels: tuple[str, ...]) -> Path:
    (tmp_path / "evalsentry.yaml").write_text(textwrap.dedent(CONFIG))
    suite = textwrap.dedent(SUITE) + "".join(
        textwrap.indent(textwrap.dedent(CASE).format(i=i), "") for i in range(6)
    )
    (tmp_path / "suite.yaml").write_text(suite)
    (tmp_path / "labels.yaml").write_text(textwrap.dedent(LABELS % labels))
    (tmp_path / "warm.md").write_text("Be warm.")
    (tmp_path / "cold.md").write_text("Be brief.")
    return tmp_path


@pytest.fixture(autouse=True)
def fake_provider() -> Iterator[None]:
    provider = FakeProvider(fake)

    def factory(max_retries: int, timeout_s: float) -> Provider:
        return provider

    register_provider("fake", factory)
    yield
    _FACTORIES.pop("fake", None)


def run(project: Path, *args: str) -> object:
    return runner.invoke(app, [*args, "-c", str(project / "evalsentry.yaml")])


def flow(project: Path) -> object:
    """Baseline on the warm prompt, then compare the cold one."""
    cfg = str(project / "evalsentry.yaml")
    assert runner.invoke(app, ["run", "-c", cfg, "-p", "warm"]).exit_code == 0
    assert runner.invoke(app, ["baseline", "update", "-c", cfg]).exit_code == 0
    assert runner.invoke(app, ["run", "-c", cfg, "-p", "cold"]).exit_code == 0
    return runner.invoke(app, ["compare", "-c", cfg])


def test_trusted_judge_gates(tmp_path: Path) -> None:
    project = make_project(tmp_path, ("pass", "pass", "fail", "fail"))
    result = flow(project)
    assert result.exit_code == EXIT_REGRESSION, result.output  # type: ignore[attr-defined]
    latest = RunResult.load(project / ".evalsentry" / "runs" / "latest.json")
    assert latest.judge_agreement is not None
    assert latest.judge_agreement.trusted_scorers == frozenset({"judge:empathy"})
    assert latest.judge_model == "j"


def test_untrusted_judge_is_advisory(tmp_path: Path) -> None:
    # People's labels contradict the judge: its scores must not block the merge.
    project = make_project(tmp_path, ("fail", "fail", "pass", "pass"))
    result = flow(project)
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
    assert "advisory, not gating: judge:empathy" in result.stdout  # type: ignore[attr-defined]
    latest = RunResult.load(project / ".evalsentry" / "runs" / "latest.json")
    assert latest.judge_agreement is not None
    assert latest.judge_agreement.rubrics[0].reason == "kappa -1.00 is below 0.60"


def test_judge_check_command(tmp_path: Path) -> None:
    project = make_project(tmp_path, ("pass", "pass", "fail", "pass"))
    result = run(project, "judge-check")
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
    out = result.stdout  # type: ignore[attr-defined]
    assert "empathy" in out
    assert "Disagreements:" in out
    assert "l4 (empathy): people said pass" in out
    saved = json.loads((project / ".evalsentry" / "runs" / "judge-agreement.json").read_text())
    assert saved["rubrics"][0]["scored"] == 4
