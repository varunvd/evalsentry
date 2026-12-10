from pathlib import Path

import pytest
from typer.testing import CliRunner

from evalsentry.cli import EXIT_INCOMPLETE, EXIT_REGRESSION, app
from evalsentry.compare import Comparison, compare_runs, compare_variant, match_baseline_variant
from evalsentry.config import ThresholdConfig
from evalsentry.errors import EvalsentryError
from evalsentry.results import RunResult, Variant
from tests.runs import make_run, suite_of

TH = ThresholdConfig(bootstrap_samples=2_000)
PASS5 = [1.0] * 5
FAIL5 = [0.0] * 5
FLAKY5 = [1.0, 1.0, 0.0, 1.0, 1.0]


def baseline_cases() -> dict[str, tuple[str, list[float]]]:
    return {
        **suite_of("refunds", 10, PASS5),
        **suite_of("angry", 10, PASS5),
        **suite_of("shipping", 10, FLAKY5),
    }


def compare(run: RunResult, base: RunResult) -> Comparison:
    return compare_variant(run, run.variants[0], base, TH)


class TestGate:
    def test_identical_runs_pass(self) -> None:
        base = make_run(baseline_cases())
        comp = compare_variant(base, base.variants[0], base, TH)
        assert comp.passed
        assert comp.failures == []
        assert {s.name: s.verdict for s in comp.suites} == {
            "angry": "unchanged",
            "refunds": "unchanged",
            "shipping": "inconclusive",  # flaky cases: too noisy to call "unchanged"
        }
        assert comp.overall.cases == 30
        assert not comp.prompt_changed

    def test_broken_suite_fails_and_is_named(self) -> None:
        base = make_run(baseline_cases())
        cases = baseline_cases()
        for i in range(3):
            cases[f"angry-{i}"] = ("angry", FAIL5)
        run = make_run(cases, sha="bbb")
        comp = compare_variant(run, run.variants[0], base, TH)
        assert not comp.passed
        angry = next(s for s in comp.suites if s.name == "angry")
        assert angry.verdict == "regressed"
        assert angry.change is not None
        assert angry.change.value == pytest.approx(-0.3)
        assert any(f.startswith("angry: score −30.0 points") for f in comp.failures)
        worse = sorted(c.case_id for c in comp.cases if c.verdict == "worse")
        assert worse == ["angry-0", "angry-1", "angry-2"]
        assert comp.prompt_changed

    def test_one_flaky_case_moving_is_noise(self) -> None:
        base = make_run(baseline_cases())
        cases = baseline_cases()
        cases["refunds-0"] = ("refunds", [1.0, 1.0, 1.0, 0.0, 1.0])
        run = make_run(cases)
        comp = compare_variant(run, run.variants[0], base, TH)
        assert comp.passed
        assert next(c for c in comp.cases if c.case_id == "refunds-0").verdict == "noise"
        # Flaky cases that scored exactly as before are "same", not "noise".
        assert next(c for c in comp.cases if c.case_id == "shipping-0").verdict == "same"

    def test_improvement_passes(self) -> None:
        base_cases = baseline_cases()
        for i in range(4):
            base_cases[f"refunds-{i}"] = ("refunds", FAIL5)
        comp = compare(make_run(baseline_cases()), make_run(base_cases))
        assert comp.passed
        refunds = next(s for s in comp.suites if s.name == "refunds")
        assert refunds.verdict == "improved"

    def test_new_and_removed_cases(self) -> None:
        base = make_run(baseline_cases())
        cases = baseline_cases()
        del cases["refunds-0"]
        cases["refunds-new"] = ("refunds", PASS5)
        comp = compare_variant(make_run(cases), make_run(cases).variants[0], base, TH)
        verdicts = {c.case_id: c.verdict for c in comp.cases}
        assert verdicts["refunds-0"] == "removed"
        assert verdicts["refunds-new"] == "new"
        assert comp.passed

    def test_incomplete_run_fails(self) -> None:
        base = make_run(baseline_cases())
        cases = baseline_cases()
        cases["refunds-0"] = ("refunds", [1.0, None, 1.0, 1.0, 1.0])  # type: ignore[list-item]
        run = make_run(cases)
        comp = compare_variant(run, run.variants[0], base, TH)
        assert comp.incomplete
        assert "no score" in comp.failures[0]

    def test_too_few_samples(self) -> None:
        few = {k: (s, v[:2]) for k, (s, v) in baseline_cases().items()}
        comp = compare_variant(make_run(few), make_run(few).variants[0], make_run(few), TH)
        assert all(c.verdict == "too few samples" for c in comp.cases)
        assert comp.overall.verdict == "no data"
        assert "run with more --repeats" in comp.failures[0]


class TestCostAndLatency:
    def test_cost_rise_beyond_limit_fails(self) -> None:
        base = make_run(baseline_cases(), cost=0.0010)
        run = make_run(baseline_cases(), cost=0.0015)
        comp = compare_variant(run, run.variants[0], base, TH)
        assert comp.overall.cost is not None
        assert comp.overall.cost.change is not None
        assert comp.overall.cost.change.value == pytest.approx(0.5)
        assert comp.overall.cost.regressed
        assert "cost: median +50% (limit +20%)" in comp.failures

    def test_cost_rise_within_limit_passes(self) -> None:
        base = make_run(baseline_cases(), cost=0.0010)
        run = make_run(baseline_cases(), cost=0.0011)
        assert compare_variant(run, run.variants[0], base, TH).passed

    def test_latency_rise(self) -> None:
        base = make_run(baseline_cases(), latency=800)
        run = make_run(baseline_cases(), latency=1200)
        comp = compare_variant(run, run.variants[0], base, TH)
        assert comp.overall.latency is not None
        assert comp.overall.latency.regressed


class TestJudgeExclusion:
    def test_scores_recomputed_without_judge(self) -> None:
        cases = suite_of("tone", 5, PASS5)
        base = make_run(cases, judge=dict.fromkeys(cases, PASS5))
        run = make_run(cases, judge=dict.fromkeys(cases, FAIL5))
        with_judge = compare_variant(run, run.variants[0], base, TH)
        assert with_judge.overall.verdict == "regressed"
        without = compare_variant(run, run.variants[0], base, TH, trusted_judges=frozenset())
        assert without.overall.verdict == "unchanged"
        assert without.passed
        assert without.excluded_judges == ["judge"]
        trusted = compare_variant(
            run, run.variants[0], base, TH, trusted_judges=frozenset({"judge"})
        )
        assert trusted.overall.verdict == "regressed"
        assert trusted.excluded_judges == []


class TestVariantMatching:
    def test_rules(self) -> None:
        def v(prompt: str, model: str) -> Variant:
            return Variant(prompt=prompt, model=model, prompt_sha="x")

        base = make_run(suite_of("a", 1, PASS5))
        base.variants = [v("v1", "m1"), v("v2", "m1"), v("v1", "m2")]
        assert match_baseline_variant(v("v2", "m1"), base) == v("v2", "m1")
        assert match_baseline_variant(v("v9", "m2"), base) == v("v1", "m2")
        with pytest.raises(EvalsentryError, match="cannot tell"):
            match_baseline_variant(v("v9", "m1"), base)

    def test_single_baseline_variant_matches_anything(self) -> None:
        base = make_run(baseline_cases(), prompt="v1")
        run = make_run(baseline_cases(), prompt="v2")
        report = compare_runs(run, base, TH)
        assert report.comparisons[0].baseline_variant.prompt == "v1"
        assert report.passed


runner = CliRunner()

CONFIG = """version: 1
prompts: [{name: v1, path: p.md}]
suites: [{path: s.yaml}]
thresholds: {bootstrap_samples: 1000}
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "evalsentry.yaml").write_text(CONFIG)
    runs = tmp_path / ".evalsentry" / "runs"
    runs.mkdir(parents=True)
    make_run(baseline_cases(), run_id="good").save(runs / "good.json")
    broken = baseline_cases()
    for i in range(4):
        broken[f"angry-{i}"] = ("angry", FAIL5)
    make_run(broken, run_id="bad").save(runs / "bad.json")
    gaps = baseline_cases()
    gaps["angry-0"] = ("angry", [None] * 5)  # type: ignore[list-item]
    make_run(gaps, run_id="gaps").save(runs / "gaps.json")
    return tmp_path


class TestCli:
    def test_baseline_then_compare(self, project: Path) -> None:
        runs = project / ".evalsentry" / "runs"
        saved = runner.invoke(
            app,
            [
                "baseline",
                "update",
                "-c",
                str(project / "evalsentry.yaml"),
                "-r",
                str(runs / "good.json"),
            ],
        )
        assert saved.exit_code == 0, saved.output
        assert RunResult.load(project / "evalsentry.baseline.json").run_id == "good"

        ok = runner.invoke(
            app, ["compare", "-c", str(project / "evalsentry.yaml"), "-r", str(runs / "good.json")]
        )
        assert ok.exit_code == 0, ok.output
        assert "PASS" in ok.stdout
        assert (runs / "comparison.json").exists()

        bad = runner.invoke(
            app, ["compare", "-c", str(project / "evalsentry.yaml"), "-r", str(runs / "bad.json")]
        )
        assert bad.exit_code == EXIT_REGRESSION
        assert "FAIL" in bad.stdout
        assert "angry" in bad.stdout

    def test_baseline_refuses_incomplete_run(self, project: Path) -> None:
        runs = project / ".evalsentry" / "runs"
        args = [
            "baseline",
            "update",
            "-c",
            str(project / "evalsentry.yaml"),
            "-r",
            str(runs / "gaps.json"),
        ]
        refused = runner.invoke(app, args)
        assert refused.exit_code == EXIT_INCOMPLETE
        assert "unscored" in refused.stderr
        assert runner.invoke(app, [*args, "--force"]).exit_code == 0

    def test_missing_baseline(self, project: Path) -> None:
        runs = project / ".evalsentry" / "runs"
        result = runner.invoke(
            app, ["compare", "-c", str(project / "evalsentry.yaml"), "-r", str(runs / "good.json")]
        )
        assert result.exit_code == 2
        assert "not found" in result.stderr
