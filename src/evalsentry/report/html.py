"""A readable, self-contained HTML report: one file, no external assets.

For every case it shows the input, what a good answer looks like, each sample's
output and every scorer's verdict with its reason, next to the baseline's
samples when there is a baseline. Everything from the model is escaped.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape

from evalsentry import __version__
from evalsentry.compare import CaseComparison, Comparison, Report
from evalsentry.report.markdown import ICON
from evalsentry.results import CaseResult, RunResult, SampleResult, Variant
from evalsentry.scorers.base import ExtractError, parse_json


def pretty(value: Any) -> str:
    """JSON (or JSON text) indented for reading; anything else as-is."""
    if isinstance(value, str):
        text: str = value
        try:
            value = parse_json(text)
        except ExtractError:
            return text
    return json.dumps(value, indent=2, ensure_ascii=False)


@dataclass
class SampleView:
    sample: SampleResult
    output: str


@dataclass
class CaseView:
    case: CaseResult
    comparison: CaseComparison | None
    samples: list[SampleView]
    baseline: list[SampleView] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        return self.comparison.verdict if self.comparison else "none"

    @property
    def failing(self) -> bool:
        return any(s.sample.passed is False or s.sample.error for s in self.samples)


@dataclass
class Section:
    variant: Variant
    comparison: Comparison | None
    cases: list[CaseView]

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.cases:
            out[c.verdict] = out.get(c.verdict, 0) + 1
        return out


def _views(samples: list[SampleResult]) -> list[SampleView]:
    return [SampleView(s, pretty(s.output) if s.output is not None else "") for s in samples]


def build_sections(
    run: RunResult, report: Report | None, baseline: RunResult | None
) -> list[Section]:
    sections = []
    for variant in run.variants:
        comp = (
            next((c for c in report.comparisons if c.variant == variant), None) if report else None
        )
        by_id = {c.case_id: c for c in comp.cases} if comp else {}
        base_cases = (
            {c.case_id: c for c in baseline.cases_for(comp.baseline_variant)}
            if baseline and comp
            else {}
        )
        order = {"worse": 0, "unscored": 1, "too few samples": 2, "noise": 3, "better": 4}
        cases = sorted(
            (
                CaseView(
                    case=c,
                    comparison=by_id.get(c.case_id),
                    samples=_views(c.samples),
                    baseline=_views(base_cases[c.case_id].samples)
                    if c.case_id in base_cases
                    else [],
                )
                for c in run.cases_for(variant)
            ),
            key=lambda v: (order.get(v.verdict, 5), not v.failing, v.case.suite, v.case.case_id),
        )
        sections.append(Section(variant=variant, comparison=comp, cases=cases))
    return sections


def _env() -> Environment:
    env = Environment(
        loader=PackageLoader("evalsentry.report", "templates"),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["pct"] = lambda v: "–" if v is None else f"{v * 100:.1f}%"
    env.filters["pts"] = lambda v: "–" if v is None else f"{v * 100:+.1f}".replace("-", "−")
    env.filters["usd"] = lambda v: "–" if v is None else f"${v:.5f}"
    env.filters["ms"] = lambda v: "–" if v is None else f"{v:,.0f} ms"
    env.filters["pretty"] = pretty
    return env


def render_html(
    run: RunResult, report: Report | None = None, baseline: RunResult | None = None
) -> str:
    template = _env().get_template("report.html.j2")
    return template.render(
        run=run,
        report=report,
        baseline=baseline,
        sections=build_sections(run, report, baseline),
        icon=ICON,
        version=__version__,
    )
