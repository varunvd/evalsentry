"""The `evalsentry` command.

Exit codes: 0 success, 1 a regression was found (from `compare`), 2 a usage or
configuration error, 3 the run was incomplete (some calls failed or, offline,
had no recorded response).
"""

from __future__ import annotations

import asyncio
import shutil
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from rich.table import Table

from evalsentry import __version__
from evalsentry.agreement import check_agreement, load_labels
from evalsentry.cases import load_suites
from evalsentry.compare import Report, compare_runs
from evalsentry.config import DEFAULT_CONFIG_NAME, Config, load_config
from evalsentry.errors import EvalsentryError
from evalsentry.judge import make_judge
from evalsentry.report.html import render_html
from evalsentry.report.markdown import render_markdown
from evalsentry.report.terminal import agreement_view, comparison_view
from evalsentry.results import RunResult
from evalsentry.runner import ProgressFn, RunSettings, run_matrix
from evalsentry.scorers.specs import JudgeSpec
from evalsentry.session import make_gateway, make_judge_gateway, select_cases, select_targets

EXIT_REGRESSION = 1
EXIT_USAGE = 2
EXIT_INCOMPLETE = 3

app = typer.Typer(
    help="Catches LLM quality regressions in pull requests, before your users do.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console(stderr=True)

ConfigOption = Annotated[
    Path,
    typer.Option("--config", "-c", help="Path to the config file.", dir_okay=False),
]


def _fail(err: EvalsentryError) -> typer.Exit:
    console.print(f"[red]error:[/red] {err}", highlight=False)
    return typer.Exit(code=EXIT_USAGE)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"evalsentry {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool | None,
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version."),
    ] = None,
) -> None:
    """Catches LLM quality regressions in pull requests, before your users do."""


@app.command()
def validate(config: ConfigOption = Path(DEFAULT_CONFIG_NAME)) -> None:
    """Check the config and every test-case file, and summarise them."""
    try:
        cfg = load_config(config)
        suites = load_suites(cfg)
    except EvalsentryError as e:
        raise _fail(e) from e
    total = sum(len(s.cases) for s in suites)
    typer.echo(f"{config}: {len(cfg.prompts)} prompt(s), {len(cfg.provider.models)} model(s)")
    for suite in suites:
        kinds = Counter(spec.type for case in suite.cases for spec in case.scorers)
        summary = ", ".join(f"{n} {k}" for k, n in sorted(kinds.items()))
        typer.echo(f"  {suite.name}: {len(suite.cases)} cases ({summary})")
    typer.secho(f"OK: {total} cases in {len(suites)} suites", fg=typer.colors.GREEN)


def _fmt_pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def _summary_table(result: RunResult) -> Table:
    table = Table(title=f"Run {result.run_id}", title_justify="left")
    for col in ("Variant", "Suite", "Cases", "Score", "Pass rate", "Cost / case", "Latency"):
        table.add_column(col, justify="left" if col in ("Variant", "Suite") else "right")
    for variant in result.variants:
        cases = result.cases_for(variant)
        for suite in sorted({c.suite for c in cases}):
            in_suite = [c for c in cases if c.suite == suite]
            scores = [s for c in in_suite for s in c.scores]
            passes = [p for c in in_suite if (p := c.pass_rate) is not None]
            costs = [x for c in in_suite if (x := c.median_cost) is not None]
            lats = [x for c in in_suite if (x := c.median_latency) is not None]
            table.add_row(
                variant.label,
                suite,
                str(len(in_suite)),
                _fmt_pct(sum(scores) / len(scores) if scores else None),
                _fmt_pct(sum(passes) / len(passes) if passes else None),
                f"${sum(costs) / len(costs):.5f}" if costs else "–",
                f"{sum(lats) / len(lats):.0f} ms" if lats else "–",
            )
    return table


def _execute(
    cfg: Config,
    prompts: list[str],
    models: list[str],
    suites: list[str],
    cases: list[str],
    repeats: int | None,
    offline: bool,
) -> RunResult:
    targets = select_targets(cfg, prompts, models)
    all_suites = load_suites(cfg)
    chosen = select_cases(all_suites, suites, cases)
    settings = RunSettings(
        repeats=repeats or cfg.run.repeats,
        max_tokens=cfg.provider.max_tokens,
        effort=cfg.provider.effort,
    )
    gateway = make_gateway(cfg, provider_name=cfg.provider.name, offline=offline)
    uses_judge = any(isinstance(s, JudgeSpec) for c in chosen for s in c.scorers)
    judge_gateway = make_judge_gateway(cfg, gateway, offline=offline) if uses_judge else None
    labels = None
    if uses_judge and cfg.judge.labels is not None:
        labels = load_labels(cfg.resolve(cfg.judge.labels), all_suites)

    total = len(targets) * len(chosen) * settings.repeats
    console.print(
        f"Running {len(chosen)} cases × {settings.repeats} samples × {len(targets)} variant(s) "
        f"= {total} samples" + (" [dim](offline: cached responses only)[/dim]" if offline else "")
    )

    async def go(advance: ProgressFn) -> RunResult:
        agreement = None
        if judge_gateway is not None and labels is not None:
            agreement = await check_agreement(judge_gateway, cfg.judge, *labels)
        result = await run_matrix(
            targets=targets,
            cases=chosen,
            settings=settings,
            gateway=gateway,
            judge=make_judge(judge_gateway, cfg.judge) if judge_gateway else None,
            judge_model=cfg.judge.model if uses_judge else None,
            judge_gateway=judge_gateway,
            progress=advance,
            root=cfg.root,
        )
        return result.model_copy(update={"judge_agreement": agreement})

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as bar:
        task = bar.add_task("samples", total=total)
        return asyncio.run(go(lambda done, _: bar.update(task, completed=done)))


@app.command()
def run(
    config: ConfigOption = Path(DEFAULT_CONFIG_NAME),
    prompt: Annotated[
        list[str] | None,
        typer.Option(
            "--prompt",
            "-p",
            help="Prompt(s) to run: a name from the config, or NAME=PATH for another file.",
        ),
    ] = None,
    model: Annotated[list[str] | None, typer.Option("--model", "-m", help="Model(s).")] = None,
    suite: Annotated[list[str] | None, typer.Option("--suite", "-s", help="Suite(s).")] = None,
    case: Annotated[list[str] | None, typer.Option("--case", help="Case id(s).")] = None,
    repeats: Annotated[
        int | None, typer.Option("--repeats", "-n", min=1, help="Samples per case.")
    ] = None,
    offline: Annotated[
        bool,
        typer.Option(
            "--offline",
            envvar="EVALSENTRY_OFFLINE",
            help="Use cached responses only; never call the API.",
        ),
    ] = False,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Where to write the results JSON.")
    ] = None,
) -> None:
    """Run the evals: every chosen prompt × model × case, several samples each."""
    try:
        cfg = load_config(config)
        result = _execute(cfg, prompt or [], model or [], suite or [], case or [], repeats, offline)
    except EvalsentryError as e:
        raise _fail(e) from e

    runs_dir = cfg.resolve(cfg.run.output_dir)
    path = result.save(output or runs_dir / f"{result.run_id}.json")
    latest = runs_dir / "latest.json"
    if path.resolve() != latest.resolve():
        latest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, latest)

    Console().print(_summary_table(result))
    if result.judge_agreement is not None:
        Console().print(agreement_view(result.judge_agreement, details=False))
    t = result.totals
    console.print(
        f"{t.calls} model calls, {t.cache_hits} from cache, "
        f"${t.spent_usd:.4f} {result.spend_label}. Results: {path}"
    )
    if not result.complete:
        console.print(
            f"[yellow]Incomplete:[/yellow] {t.errors} sample(s) have no score. "
            "See the results file for the errors."
        )
        raise typer.Exit(code=EXIT_INCOMPLETE)


def _latest_run(cfg: Config) -> Path:
    return cfg.resolve(cfg.run.output_dir) / "latest.json"


MarkdownOption = Annotated[
    Path | None,
    typer.Option("--markdown", help="Also write the PR-comment Markdown to this file."),
]
ReportUrlOption = Annotated[
    str | None, typer.Option("--report-url", help="Link to the HTML report, for the comment.")
]


def _compare(cfg: Config, current: RunResult, base: RunResult) -> Report:
    trusted = current.judge_agreement.trusted_scorers if current.judge_agreement else frozenset()
    return compare_runs(current, base, cfg.thresholds, trusted_judges=trusted)


RunOption = Annotated[
    Path | None,
    typer.Option("--run", "-r", help="Results file to use. Default: the latest run."),
]


@app.command()
def compare(
    config: ConfigOption = Path(DEFAULT_CONFIG_NAME),
    baseline: Annotated[
        Path | None,
        typer.Option("--baseline", "-b", help="Baseline file. Default: `baseline` in the config."),
    ] = None,
    run_file: RunOption = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Where to write the comparison JSON."),
    ] = None,
    markdown: MarkdownOption = None,
    report_url: ReportUrlOption = None,
) -> None:
    """Compare a run with the baseline. Exits 1 if quality, cost or speed regressed."""
    try:
        cfg = load_config(config)
        current = RunResult.load(run_file or _latest_run(cfg))
        base = RunResult.load(baseline or cfg.resolve(cfg.baseline))
        report = _compare(cfg, current, base)
    except EvalsentryError as e:
        raise _fail(e) from e
    if markdown is not None:
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(render_markdown(report, current, report_url=report_url), "utf-8")

    out = output or cfg.resolve(cfg.run.output_dir) / "comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    stdout = Console()
    for comparison in report.comparisons:
        stdout.print(comparison_view(comparison))
        stdout.print()
    console.print(f"Comparison: {out}")
    if any(c.incomplete for c in report.comparisons):
        raise typer.Exit(code=EXIT_INCOMPLETE)
    if not report.passed:
        raise typer.Exit(code=EXIT_REGRESSION)


baseline_app = typer.Typer(help="Manage the saved baseline.", no_args_is_help=True)
app.add_typer(baseline_app, name="baseline")


@baseline_app.command("update")
def baseline_update(
    config: ConfigOption = Path(DEFAULT_CONFIG_NAME),
    run_file: RunOption = None,
    force: Annotated[
        bool, typer.Option("--force", help="Save even if some samples have no score.")
    ] = False,
) -> None:
    """Save a run (the latest by default) as the new baseline."""
    try:
        cfg = load_config(config)
        result = RunResult.load(run_file or _latest_run(cfg))
    except EvalsentryError as e:
        raise _fail(e) from e
    if not result.complete and not force:
        console.print(
            f"[red]error:[/red] run {result.run_id} has {result.totals.errors} unscored "
            "sample(s); a baseline with gaps would hide regressions. Re-run, or pass --force."
        )
        raise typer.Exit(code=EXIT_INCOMPLETE)
    target = result.save(cfg.resolve(cfg.baseline))
    variants = ", ".join(v.label for v in result.variants)
    console.print(f"Baseline saved to {target} (run {result.run_id}: {variants})")


@app.command("judge-check")
def judge_check(
    config: ConfigOption = Path(DEFAULT_CONFIG_NAME),
    offline: Annotated[
        bool,
        typer.Option("--offline", envvar="EVALSENTRY_OFFLINE", help="Cached responses only."),
    ] = False,
) -> None:
    """Check the judge against the human-labelled examples, per rubric."""
    try:
        cfg = load_config(config)
        if cfg.judge.labels is None:
            raise EvalsentryError("set judge.labels in the config to a labelled-examples file")
        examples, rubrics = load_labels(cfg.resolve(cfg.judge.labels), load_suites(cfg))
        gateway = make_gateway(cfg, provider_name=cfg.judge.provider, offline=offline)
        report = asyncio.run(check_agreement(gateway, cfg.judge, examples, rubrics))
    except EvalsentryError as e:
        raise _fail(e) from e
    out = cfg.resolve(cfg.run.output_dir) / "judge-agreement.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    Console().print(agreement_view(report, details=True))
    console.print(f"Judge agreement: {out}")


@app.command()
def report(
    config: ConfigOption = Path(DEFAULT_CONFIG_NAME),
    run_file: RunOption = None,
    baseline: Annotated[
        Path | None,
        typer.Option(
            "--baseline",
            "-b",
            help="Baseline to compare with. Default: the config's, if it exists.",
        ),
    ] = None,
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Where to write the HTML report.")
    ] = Path("evalsentry-report.html"),
    markdown: MarkdownOption = None,
    report_url: ReportUrlOption = None,
) -> None:
    """Write the HTML report: every case, every sample's output, every scorer's reason."""
    try:
        cfg = load_config(config)
        current = RunResult.load(run_file or _latest_run(cfg))
        base_path = baseline or cfg.resolve(cfg.baseline)
        base = RunResult.load(base_path) if baseline or base_path.exists() else None
        comparison = _compare(cfg, current, base) if base else None
    except EvalsentryError as e:
        raise _fail(e) from e
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html(current, comparison, base), encoding="utf-8")
    console.print(f"HTML report: {output}")
    if markdown is not None:
        if comparison is None:
            console.print("[yellow]No baseline, so no PR comment was written.[/yellow]")
        else:
            markdown.parent.mkdir(parents=True, exist_ok=True)
            text = render_markdown(comparison, current, report_url=report_url)
            markdown.write_text(text, encoding="utf-8")
            console.print(f"PR comment: {markdown}")
