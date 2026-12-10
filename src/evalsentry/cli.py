"""The `evalsentry` command."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Annotated

import typer

from evalsentry import __version__
from evalsentry.cases import load_suites
from evalsentry.config import DEFAULT_CONFIG_NAME, load_config
from evalsentry.errors import EvalsentryError

app = typer.Typer(
    help="Catches LLM quality regressions in pull requests, before your users do.",
    no_args_is_help=True,
    add_completion=False,
)

ConfigOption = Annotated[
    Path,
    typer.Option("--config", "-c", help="Path to the config file.", dir_okay=False),
]


def _fail(err: EvalsentryError) -> typer.Exit:
    typer.secho(f"error: {err}", fg=typer.colors.RED, err=True)
    return typer.Exit(code=2)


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
