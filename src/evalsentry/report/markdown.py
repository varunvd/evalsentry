"""The pull-request comment, in GitHub-flavoured Markdown.

The first line is a hidden marker, so the GitHub Action can find its previous
comment and update it instead of adding a new one on every push.
"""

from __future__ import annotations

from evalsentry.agreement import AgreementReport
from evalsentry.compare import CaseComparison, Comparison, GroupComparison, MetricChange, Report
from evalsentry.results import RunResult

MARKER = "<!-- evalsentry -->"

ICON = {
    "regressed": "🔴 regressed",
    "improved": "🟢 improved",
    "unchanged": "⚪ unchanged",
    "inconclusive": "🟡 inconclusive",
    "no data": "⚫ no data",
    "worse": "🔴 worse",
    "better": "🟢 better",
    "noise": "🟡 noise",
    "same": "⚪ same",
    "new": "🆕 new",
    "removed": "➖ removed",
    "unscored": "⚠️ unscored",
    "too few samples": "⚠️ too few samples",
}


def esc(text: str) -> str:
    """Escape text for a Markdown table cell."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def pts(value: float | None, bold: bool = False) -> str:
    if value is None:
        return "–"
    text = f"{value * 100:+.1f}".replace("-", "−")
    return f"**{text}**" if bold else text


def interval(group: GroupComparison | CaseComparison) -> str:
    if group.change is None:
        return "–"
    low = f"{group.change.low * 100:+.1f}".replace("-", "−")
    high = f"{group.change.high * 100:+.1f}".replace("-", "−")
    return f"{low} … {high}"


def money(value: float | None) -> str:
    if value is None:
        return "–"
    return f"${value:.4f}" if value >= 0.001 else f"${value:.5f}"


def ms(value: float | None) -> str:
    if value is None:
        return "–"
    return f"{value / 1000:.2f} s" if value >= 1000 else f"{value:.0f} ms"


def metric(m: MetricChange | None, fmt: str) -> str:
    if m is None or m.change is None:
        return "–"
    now = money(m.current_median) if fmt == "money" else ms(m.current_median)
    change = f"{m.change.value * 100:+.0f}%".replace("-", "−")
    flag = " 🔴" if m.regressed else ""
    return f"{now} ({change}){flag}"


def _suite_row(g: GroupComparison, overall: bool = False) -> str:
    name = f"**{esc(g.name)}**" if overall else f"`{esc(g.name)}`"
    cases = str(g.cases) if g.compared == g.cases else f"{g.compared}/{g.cases}"
    cells = [
        "**All cases**" if overall else name,
        cases,
        pct(g.baseline_mean),
        pct(g.current_mean),
        pts(g.change.value if g.change else None, bold=g.verdict == "regressed"),
        interval(g),
        f"{pct(g.baseline_pass_rate)} → {pct(g.current_pass_rate)}",
        metric(g.cost, "money"),
        metric(g.latency, "time"),
        ICON[g.verdict],
    ]
    return "| " + " | ".join(cells) + " |"


def _headline(comp: Comparison) -> str:
    if comp.passed:
        improved = [s.name for s in comp.suites if s.verdict == "improved"]
        extra = f"; improved: {', '.join(f'`{n}`' for n in improved)}" if improved else ""
        return f"## ✅ evalsentry: no regression beyond the noise{extra}"
    if comp.incomplete:
        return "## ⚠️ evalsentry: incomplete run, cannot judge this change"
    regressed = [s.name for s in comp.suites if s.verdict == "regressed"]
    if regressed:
        names = ", ".join(f"`{n}`" for n in regressed)
        return f"## ❌ evalsentry: quality regression in {names}"
    return "## ❌ evalsentry: regression"


def _judge_line(agreement: AgreementReport | None, comp: Comparison) -> str | None:
    if agreement is None:
        if comp.excluded_judges:
            return (
                "Judge scores are **advisory** (no human-labelled examples to check the judge "
                "against), so they do not gate."
            )
        return None
    parts = []
    for r in agreement.rubrics:
        kappa = "–" if r.kappa is None else f"{r.kappa:.2f}"
        state = "gates" if r.trusted else f"advisory: {r.reason}"
        parts.append(
            f"`{esc(r.rubric)}` agrees with people on {pct(r.agreement)} of {r.scored} "
            f"examples, κ = {kappa} ({state})"
        )
    return "Judge check: " + "; ".join(parts) + "."


def _cases_section(comp: Comparison) -> list[str]:
    moved = [c for c in comp.cases if c.verdict not in ("same", "noise")]
    counts: dict[str, int] = {}
    for c in comp.cases:
        counts[c.verdict] = counts.get(c.verdict, 0) + 1
    summary_bits = [
        f"{counts[v]} {label}"
        for v, label in (
            ("worse", "worse"),
            ("better", "better"),
            ("noise", "moved within the noise"),
            ("new", "new"),
            ("removed", "removed"),
            ("too few samples", "with too few samples"),
            ("unscored", "unscored"),
        )
        if counts.get(v)
    ]
    if not summary_bits:
        return [f"<sub>All {len(comp.cases)} cases scored as before.</sub>"]
    lines = [
        "<details>",
        f"<summary>Cases: {', '.join(summary_bits)}</summary>",
        "",
    ]
    if moved:
        lines += [
            "| Case | Suite | Baseline | Now | Change | Pass rate | |",
            "|---|---|--:|--:|--:|--:|---|",
        ]
        order = {"worse": 0, "unscored": 1, "too few samples": 2, "new": 3, "removed": 4}
        for c in sorted(moved, key=lambda c: (order.get(c.verdict, 9), c.case_id)):
            lines.append(
                f"| `{esc(c.case_id)}` | `{esc(c.suite)}` | {pct(c.baseline_mean)} | "
                f"{pct(c.current_mean)} | {pts(c.change.value if c.change else None)} | "
                f"{pct(c.baseline_pass_rate)} → {pct(c.current_pass_rate)} | {ICON[c.verdict]} |"
            )
        lines.append("")
    lines += [
        "Single cases do not gate on their own: across dozens of cases, a few always look "
        "worse by chance. They explain the suite results above.",
        "</details>",
    ]
    return lines


def _comparison(comp: Comparison, run: RunResult, multi: bool) -> list[str]:
    th = comp.thresholds
    lines = [] if not multi else [f"### `{esc(comp.variant.label)}`", ""]
    if not multi:
        lines += [_headline(comp), ""]
    changed = " (prompt changed)" if comp.prompt_changed else ""
    lines += [
        f"**`{esc(comp.variant.label)}`**{changed} compared with baseline "
        f"**`{esc(comp.baseline_variant.label)}`**: {comp.overall.cases} cases, "
        f"{run.repeats} samples each.",
        "",
        f"| Suite | Cases | Baseline | Now | Change (pts) | {th.confidence:.0%} interval | "
        "Pass rate | Cost / sample | Latency | Verdict |",
        "|---|--:|--:|--:|--:|--:|--:|--:|--:|---|",
        *(_suite_row(g) for g in comp.suites),
        _suite_row(comp.overall, overall=True),
        "",
    ]
    if comp.failures:
        lines += ["**Why this check failed**", ""]
        lines += [f"- {esc(f)}" for f in comp.failures]
        lines.append("")
    if judge := _judge_line(run.judge_agreement, comp):
        lines += [judge, ""]
    lines += _cases_section(comp)
    lines.append("")
    return lines


HOW_TO_READ = """<details>
<summary>How to read this</summary>

Each case runs several times, because LLM output varies from run to run. The
interval shows how far a suite's score could move by chance alone; it comes from
resampling every case's own samples 10,000 times.

- 🔴 **regressed**: the whole interval is below −{min_effect} points. The drop is
  larger than the noise *and* large enough to matter. This fails the check.
- ⚪ **unchanged**: the whole interval is within ±{min_effect} points.
- 🟡 **inconclusive**: the interval crosses a boundary. The data cannot tell;
  more samples per case would. This does not fail the check.
- Cost and latency fail the check when the median rises by more than
  {cost}% / {latency}% and the rise is larger than the noise.
</details>"""


def _multi_headline(comparisons: list[Comparison]) -> str:
    failed = [c for c in comparisons if not c.passed]
    if not failed:
        return f"## ✅ evalsentry: no regression in {len(comparisons)} variants"
    parts = []
    for comp in failed:
        regressed = [s.name for s in comp.suites if s.verdict == "regressed"]
        where = f" in {', '.join(f'`{n}`' for n in regressed)}" if regressed else ""
        parts.append(f"`{esc(comp.variant.label)}` regressed{where}")
    return "## ❌ evalsentry: " + "; ".join(parts)


def render_markdown(report: Report, run: RunResult, *, report_url: str | None = None) -> str:
    multi = len(report.comparisons) > 1
    lines = [MARKER]
    comparisons = report.comparisons
    if multi:
        # Failing variants first: they are what the reviewer needs to see.
        comparisons = sorted(comparisons, key=lambda c: c.passed)
        lines += [_multi_headline(comparisons), ""]
    for comp in comparisons:
        lines += _comparison(comp, run, multi)
    th = report.comparisons[0].thresholds if report.comparisons else None
    if th is not None:
        lines += [
            HOW_TO_READ.format(
                min_effect=f"{th.min_effect * 100:g}",
                cost=f"{th.max_cost_increase * 100:g}",
                latency=f"{th.max_latency_increase * 100:g}",
            ),
            "",
        ]
    t = run.totals
    footer = [
        f"run `{run.run_id}`",
        f"commit `{run.git_commit[:7]}`" if run.git_commit else None,
        f"{t.calls} model calls ({t.cache_hits} cached), ${t.spent_usd:.2f} {run.spend_label}",
        f"[full report]({report_url})" if report_url else None,
    ]
    lines.append("<sub>" + " · ".join(p for p in footer if p) + "</sub>")
    return "\n".join(lines) + "\n"
