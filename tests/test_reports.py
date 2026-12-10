from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from evalsentry.cli import app
from evalsentry.compare import compare_runs
from evalsentry.config import ThresholdConfig
from evalsentry.report.html import pretty, render_html
from evalsentry.report.markdown import MARKER, esc, render_markdown
from evalsentry.results import RunResult
from tests.runs import make_run, suite_of

TH = ThresholdConfig(bootstrap_samples=1_000)
ROOT = Path(__file__).resolve().parent.parent


def base_cases() -> dict[str, tuple[str, list[float]]]:
    return {**suite_of("refunds", 8, [1.0] * 5), **suite_of("angry", 8, [1.0] * 5)}


def broken_cases() -> dict[str, tuple[str, list[float]]]:
    cases = base_cases()
    for i in range(3):
        cases[f"angry-{i}"] = ("angry", [0.0] * 5)
    return cases


@pytest.fixture
def baseline() -> RunResult:
    return make_run(base_cases(), run_id="base")


@pytest.fixture
def bad() -> RunResult:
    run = make_run(broken_cases(), prompt="v2", sha="bbb", run_id="bad")
    run.git_commit = "0123456789abcdef"
    return run


class TestMarkdown:
    def test_failing_comment(self, baseline: RunResult, bad: RunResult) -> None:
        md = render_markdown(compare_runs(bad, baseline, TH), bad, report_url="https://x/report")
        assert md.startswith(MARKER + "\n")
        assert "## ❌ evalsentry: quality regression in `angry`" in md
        assert "**`v2 @ claude-sonnet-5-5`** (prompt changed)" in md
        assert "| `angry` | 8 | 100.0% | 62.5% | **−37.5** |" in md
        assert "🔴 regressed" in md
        assert "**Why this check failed**" in md
        assert "| `angry-0` | `angry` | 100.0% | 0.0% | −100.0 |" in md
        assert "Cases: 3 worse" in md
        assert "commit `0123456`" in md
        assert "[full report](https://x/report)" in md

    def test_passing_comment(self, baseline: RunResult) -> None:
        run = make_run(base_cases(), run_id="same")
        md = render_markdown(compare_runs(run, baseline, TH), run)
        assert "## ✅ evalsentry: no regression beyond the noise" in md
        assert "Why this check failed" not in md
        assert "All 16 cases scored as before." in md

    def test_table_cells_are_escaped(self) -> None:
        assert esc("a|b\nc") == "a\\|b c"

    def test_tables_are_well_formed(self, baseline: RunResult, bad: RunResult) -> None:
        md = render_markdown(compare_runs(bad, baseline, TH), bad)
        tables: list[list[str]] = []
        for line in md.splitlines():
            if line.startswith("|"):
                if not tables or not tables[-1]:
                    tables.append([])
                tables[-1].append(line)
            elif tables and tables[-1]:
                tables.append([])
        for table in filter(None, tables):
            widths = {row.replace("\\|", "").count("|") for row in table}
            assert len(widths) == 1, table


class TestHtml:
    def test_contains_cases_outputs_and_reasons(self, baseline: RunResult, bad: RunResult) -> None:
        html = render_html(bad, compare_runs(bad, baseline, TH), baseline)
        assert "Regression: this change should not merge" in html
        assert "angry-0" in html
        assert 'data-verdict="worse"' in html
        assert "Baseline samples (v1 @ claude-sonnet-5-5)" in html
        assert "json_match" in html
        # Worse cases are listed first.
        assert html.index('data-verdict="worse"') < html.index('data-verdict="same"')

    def test_model_output_is_escaped(self, baseline: RunResult) -> None:
        run = make_run(base_cases(), run_id="x")
        run.cases[0].samples[0].output = "<script>alert(1)</script>"
        html = render_html(run, compare_runs(run, baseline, TH), baseline)
        assert "<script>alert(1)</script>" not in html
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html

    def test_without_baseline(self) -> None:
        run = make_run(base_cases())
        html = render_html(run)
        assert "No baseline comparison" in html
        assert "refunds-0" in html

    def test_pretty(self) -> None:
        assert pretty('{"a":1}') == '{\n  "a": 1\n}'
        assert pretty("```json\n[1]\n```") == "[\n  1\n]"
        assert pretty("plain text") == "plain text"
        assert pretty({"ticket": "hi"}) == '{\n  "ticket": "hi"\n}'


runner = CliRunner()


def test_report_command(tmp_path: Path, baseline: RunResult, bad: RunResult) -> None:
    (tmp_path / "evalsentry.yaml").write_text(
        "version: 1\nprompts: [{name: v1, path: p.md}]\nsuites: [{path: s.yaml}]\n"
    )
    runs = tmp_path / ".evalsentry" / "runs"
    bad.save(runs / "latest.json")
    cfg = str(tmp_path / "evalsentry.yaml")

    alone = runner.invoke(app, ["report", "-c", cfg, "-o", str(tmp_path / "r.html")])
    assert alone.exit_code == 0, alone.output
    assert "No baseline comparison" in (tmp_path / "r.html").read_text()

    baseline.save(tmp_path / "evalsentry.baseline.json")
    md = tmp_path / "comment.md"
    result = runner.invoke(
        app, ["report", "-c", cfg, "-o", str(tmp_path / "r.html"), "--markdown", str(md)]
    )
    assert result.exit_code == 0, result.output
    assert "Regression" in (tmp_path / "r.html").read_text()
    assert md.read_text().startswith(MARKER)

    compared = runner.invoke(app, ["compare", "-c", cfg, "--markdown", str(tmp_path / "c.md")])
    assert compared.exit_code == 1
    assert "quality regression" in (tmp_path / "c.md").read_text()


class TestActionFiles:
    def load(self, path: str) -> Any:
        return yaml.safe_load((ROOT / path).read_text())

    def test_action_steps_and_outputs(self) -> None:
        action = self.load("action.yml")
        steps = [s["name"] for s in action["runs"]["steps"]]
        assert steps.index("Compare with baseline") < steps.index("Upload report")
        assert steps.index("Upload report") < steps.index("Write PR comment")
        assert steps[-1] == "Gate"
        assert set(action["outputs"]) == {"passed", "comment-file"}
        for step in action["runs"]["steps"]:
            # Inputs reach shell scripts through env, never by interpolation.
            assert "${{ inputs." not in step.get("run", "")

    def test_comment_marker_matches(self) -> None:
        assert MARKER in (ROOT / "action.yml").read_text()

    def test_demo_workflow(self) -> None:
        workflow = self.load(".github/workflows/evalsentry.yml")
        assert workflow["permissions"]["pull-requests"] == "write"
        step = workflow["jobs"]["evals"]["steps"][-1]
        assert step["uses"] == "./"
        assert step["with"]["offline"] == "true"


def test_subscription_runs_are_not_called_spent(baseline: RunResult) -> None:
    assert baseline.spend_label == "spent"
    sub = baseline.model_copy(update={"provider": "claude-code"})
    assert sub.spend_label == "at API prices, not billed"
    assert "not billed" in render_markdown(compare_runs(sub, baseline, TH), sub)
    assert "not billed" in render_html(sub)


def test_multi_variant_headline_names_the_regression(baseline: RunResult) -> None:
    two = make_run(broken_cases(), prompt="v2", sha="bbb", run_id="two")
    good = make_run(base_cases(), run_id="one")
    two.variants = [*good.variants, *two.variants]
    two.cases = [*good.cases, *two.cases]
    report = compare_runs(two, baseline, TH)
    md = render_markdown(report, two)
    assert "## ❌ evalsentry: `v2 @ claude-sonnet-5-5` regressed in `angry`" in md
    # The failing variant is shown first.
    assert md.index("### `v2 @") < md.index("### `v1 @")
    assert "angry: score −37.5 points" in md
