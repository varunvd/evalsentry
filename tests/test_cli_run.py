import json
import textwrap
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evalsentry.cli import EXIT_INCOMPLETE, app
from evalsentry.providers import _FACTORIES, Provider, register_provider
from evalsentry.providers.base import CompletionRequest
from evalsentry.results import RunResult
from tests.fakes import FakeProvider

runner = CliRunner()

CONFIG = """
    version: 1
    provider:
      name: fake
      models: [claude-sonnet-5-5]
    prompts:
      - name: v1
        path: prompts/v1.md
    suites:
      - path: evals/refunds.yaml
    run:
      repeats: 2
      requests_per_minute: 100000
"""

SUITE = """
    suite: refunds
    cases:
      - id: late-parcel
        input: {ticket: "My parcel is late, refund please"}
        expected: {category: refund}
        scorers: [{type: json_match}]
      - id: wrong-size
        input: {ticket: "Wrong size, can I swap it?"}
        expected: {category: exchange}
        scorers: [{type: json_match}]
"""


def answer(request: CompletionRequest, n: int) -> str:
    category = "refund" if "refund" in request.messages[0].content else "exchange"
    return json.dumps({"category": category})


@pytest.fixture
def project(tmp_path: Path) -> Iterator[Path]:
    (tmp_path / "prompts").mkdir()
    (tmp_path / "evals").mkdir()
    (tmp_path / "evalsentry.yaml").write_text(textwrap.dedent(CONFIG))
    (tmp_path / "evals" / "refunds.yaml").write_text(textwrap.dedent(SUITE))
    (tmp_path / "prompts" / "v1.md").write_text(
        "<!-- system -->\nTriage.\n<!-- user -->\n{{ticket}}"
    )
    fake = FakeProvider(answer)

    def factory(max_retries: int, timeout_s: float) -> Provider:
        return fake

    register_provider("fake", factory)
    yield tmp_path
    _FACTORIES.pop("fake", None)


def test_run_writes_results_and_latest(project: Path) -> None:
    result = runner.invoke(app, ["run", "-c", str(project / "evalsentry.yaml")])
    assert result.exit_code == 0, result.output
    assert "refunds" in result.stdout
    assert "100.0%" in result.stdout
    latest = RunResult.load(project / ".evalsentry" / "runs" / "latest.json")
    assert len(latest.cases) == 2
    assert all(len(c.samples) == 2 for c in latest.cases)
    assert (project / ".evalsentry" / "calls.jsonl").read_text().count("\n") == 4


def test_offline_rerun_uses_cache(project: Path) -> None:
    runner.invoke(app, ["run", "-c", str(project / "evalsentry.yaml")])
    result = runner.invoke(app, ["run", "-c", str(project / "evalsentry.yaml"), "--offline"])
    assert result.exit_code == 0, result.output
    assert "4 from cache" in result.stderr


def test_offline_without_recordings_is_incomplete(project: Path) -> None:
    result = runner.invoke(app, ["run", "-c", str(project / "evalsentry.yaml"), "--offline"])
    assert result.exit_code == EXIT_INCOMPLETE
    assert "Incomplete" in result.stderr


def test_filters_and_repeats(project: Path) -> None:
    out = project / "one.json"
    result = runner.invoke(
        app,
        [
            "run",
            "-c",
            str(project / "evalsentry.yaml"),
            "--case",
            "late-parcel",
            "-n",
            "3",
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    loaded = RunResult.load(out)
    assert [c.case_id for c in loaded.cases] == ["late-parcel"]
    assert loaded.repeats == 3


def test_unknown_suite(project: Path) -> None:
    result = runner.invoke(app, ["run", "-c", str(project / "evalsentry.yaml"), "-s", "nope"])
    assert result.exit_code == 2
    assert "unknown suite" in result.stderr


def test_prompt_file_not_in_config(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (project / "candidate.md").write_text("<!-- system -->\nTriage, v2.\n<!-- user -->\n{{ticket}}")
    monkeypatch.chdir(project)
    cfg = str(project / "evalsentry.yaml")
    result = runner.invoke(app, ["run", "-c", cfg, "-p", "v1", "-p", "v2=candidate.md"])
    assert result.exit_code == 0, result.output
    run = RunResult.load(project / ".evalsentry" / "runs" / "latest.json")
    assert [v.prompt for v in run.variants] == ["v1", "v2"]
    assert run.variants[0].prompt_sha != run.variants[1].prompt_sha

    bad = runner.invoke(app, ["run", "-c", cfg, "-p", "=candidate.md"])
    assert bad.exit_code == 2
    assert "expected NAME=PATH" in bad.output
    twice = runner.invoke(app, ["run", "-c", cfg, "-p", "v1", "-p", "v1=candidate.md"])
    assert "used twice" in twice.output
