"""Rich tables for the terminal."""

from __future__ import annotations

from rich.console import Group
from rich.table import Table
from rich.text import Text

from evalsentry.compare import Comparison, GroupComparison, Interval, MetricChange

VERDICT_STYLE = {
    "regressed": "bold red",
    "improved": "green",
    "unchanged": "dim",
    "inconclusive": "yellow",
    "no data": "dim",
    "worse": "red",
    "better": "green",
    "same": "dim",
    "noise": "yellow",
    "new": "cyan",
    "removed": "cyan",
    "unscored": "magenta",
    "too few samples": "magenta",
}


def pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def points(interval: Interval | None) -> str:
    if interval is None:
        return "–"
    return f"{interval.value * 100:+.1f}"


def span(interval: Interval | None, scale: float = 100, unit: str = "") -> str:
    if interval is None:
        return "–"
    return f"{interval.low * scale:+.1f}{unit} … {interval.high * scale:+.1f}{unit}"


def _verdict(text: str) -> Text:
    return Text(text, style=VERDICT_STYLE.get(text, ""))


def _metric(m: MetricChange | None) -> str:
    if m is None or m.change is None:
        return "–"
    return f"{m.change.value * 100:+.0f}%"


def comparison_view(comp: Comparison) -> Group:
    header = Text.assemble(
        ("Comparing ", ""),
        (comp.variant.label, "bold"),
        (" with baseline ", ""),
        (comp.baseline_variant.label, "bold"),
    )
    if comp.prompt_changed:
        header.append("  (prompt text changed)", style="dim")
    if comp.exclude_judge:
        header.append("  (judge scores excluded)", style="yellow")

    suites = Table(show_edge=False, header_style="bold")
    interval = f"{comp.thresholds.confidence:.0%} interval"
    for col in ("Suite", "Cases", "Baseline", "Now", "Change", interval, "Cost", "Latency"):
        suites.add_column(col, justify="left" if col == "Suite" else "right")
    suites.add_column("Verdict")

    def row(g: GroupComparison, bold: bool = False) -> None:
        suites.add_row(
            Text(g.name, style="bold" if bold else ""),
            f"{g.compared}/{g.cases}" if g.compared != g.cases else str(g.cases),
            pct(g.baseline_mean),
            pct(g.current_mean),
            points(g.change),
            span(g.change),
            _metric(g.cost),
            _metric(g.latency),
            _verdict(g.verdict),
        )

    for g in comp.suites:
        row(g)
    suites.add_section()
    row(comp.overall, bold=True)

    parts: list[Table | Text] = [header, suites]
    moved = [
        c
        for c in comp.cases
        if c.verdict in ("worse", "better", "new", "removed", "unscored", "too few samples")
    ]
    if moved:
        cases = Table(
            show_edge=False, header_style="bold", title="Cases that changed", title_justify="left"
        )
        for col in ("Case", "Suite", "Baseline", "Now", "Change"):
            cases.add_column(
                col, justify="right" if col in ("Baseline", "Now", "Change") else "left"
            )
        cases.add_column("Verdict")
        for c in sorted(moved, key=lambda c: c.change.value if c.change else 0):
            cases.add_row(
                c.case_id,
                c.suite,
                pct(c.baseline_mean),
                pct(c.current_mean),
                points(c.change),
                _verdict(c.verdict),
            )
        parts.append(cases)
    noise = sum(1 for c in comp.cases if c.verdict == "noise")
    if noise:
        parts.append(
            Text(
                f"{noise} case(s) moved within the noise and are not counted as changes.",
                style="dim",
            )
        )

    if comp.passed:
        parts.append(Text("PASS: no regression beyond the noise.", style="bold green"))
    else:
        parts.append(Text("FAIL:", style="bold red"))
        parts.extend(Text(f"  - {reason}", style="red") for reason in comp.failures)
    return Group(*parts)
