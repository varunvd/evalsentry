import json
import textwrap
from pathlib import Path

import pytest

from evalsentry.cases import load_suite, load_suites
from evalsentry.config import DEFAULT_MODEL, load_config
from evalsentry.errors import ConfigError
from evalsentry.scorers.specs import JsonSchemaSpec, JudgeSpec


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")
    return path


MINIMAL_CONFIG = """
    version: 1
    prompts:
      - name: v1
        path: prompts/v1.md
    suites:
      - path: evals/refunds.yaml
"""

REFUNDS = """
    suite: refunds
    description: Customers asking for their money back.
    rubrics:
      empathy: |
        5 = acknowledges the problem and says what happens next.
        1 = dismissive.
    defaults:
      scorers:
        - type: json_schema
          schema_path: ../schemas/triage.json
    cases:
      - id: refund-late
        input:
          ticket: "My parcel is three weeks late, I want my money back."
        expected:
          category: refund
        scorers:
          - type: json_match
          - type: judge
            rubric: empathy
          - type: cost
            max_usd: 0.01
      - id: refund-own-scorers-only
        input: "plain string input"
        inherit_scorers: false
        scorers:
          - type: contains
            values: [refund]
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    write(tmp_path / "evalsentry.yaml", MINIMAL_CONFIG)
    write(tmp_path / "evals" / "refunds.yaml", REFUNDS)
    (tmp_path / "schemas").mkdir()
    (tmp_path / "schemas" / "triage.json").write_text(
        json.dumps({"type": "object", "required": ["category"]})
    )
    return tmp_path


class TestConfig:
    def test_defaults(self, project: Path) -> None:
        cfg = load_config(project / "evalsentry.yaml", env={})
        assert cfg.provider.name == "anthropic"
        assert cfg.provider.models == [DEFAULT_MODEL]
        assert cfg.judge.model == DEFAULT_MODEL
        assert cfg.run.repeats == 5
        assert cfg.thresholds.min_effect == 0.05
        assert cfg.root == project.resolve()

    def test_paths_resolve_against_config_dir(self, project: Path) -> None:
        cfg = load_config(project / "evalsentry.yaml", env={})
        assert cfg.resolve(cfg.baseline) == project.resolve() / "evalsentry.baseline.json"

    def test_env_overrides(self, project: Path) -> None:
        env = {
            "EVALSENTRY_PROVIDER": "openai",
            "EVALSENTRY_MODEL": "some-model",
            "EVALSENTRY_JUDGE_MODEL": "judge-model",
        }
        cfg = load_config(project / "evalsentry.yaml", env=env)
        assert cfg.provider.name == "openai"
        assert cfg.provider.models == ["some-model"]
        assert cfg.judge.model == "judge-model"

    def test_unknown_key_is_an_error(self, project: Path) -> None:
        write(project / "evalsentry.yaml", MINIMAL_CONFIG + "    tresholds: {}\n")
        with pytest.raises(ConfigError, match="tresholds"):
            load_config(project / "evalsentry.yaml", env={})

    def test_error_names_the_field(self, project: Path) -> None:
        write(project / "evalsentry.yaml", MINIMAL_CONFIG + "    run:\n      repeats: 0\n")
        with pytest.raises(ConfigError, match=r"run\.repeats"):
            load_config(project / "evalsentry.yaml", env={})

    def test_duplicate_prompt_names(self, project: Path) -> None:
        text = MINIMAL_CONFIG.replace(
            "        path: prompts/v1.md",
            "        path: prompts/v1.md\n      - name: v1\n        path: prompts/v1b.md",
        )
        write(project / "evalsentry.yaml", text)
        with pytest.raises(ConfigError, match="unique"):
            load_config(project / "evalsentry.yaml", env={})

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="file not found"):
            load_config(tmp_path / "nope.yaml", env={})

    def test_unknown_prompt(self, project: Path) -> None:
        cfg = load_config(project / "evalsentry.yaml", env={})
        with pytest.raises(ConfigError, match="unknown prompt 'v9'"):
            cfg.prompt("v9")


class TestCases:
    def test_defaults_inherited_and_resolved(self, project: Path) -> None:
        suite = load_suite(project / "evals" / "refunds.yaml")
        assert suite.name == "refunds"
        case = suite.cases[0]
        assert case.suite == "refunds"
        assert [s.type for s in case.scorers] == ["json_schema", "json_match", "judge", "cost"]
        schema = case.scorers[0]
        assert isinstance(schema, JsonSchemaSpec)
        assert schema.json_schema["required"] == ["category"]
        judge = case.scorers[2]
        assert isinstance(judge, JudgeSpec)
        assert judge.rubric.startswith("5 = acknowledges")
        assert judge.label == "judge:empathy"

    def test_scorers_ordered_cheapest_first(self, project: Path) -> None:
        case = load_suite(project / "evals" / "refunds.yaml").cases[0]
        assert [s.kind for s in case.ordered_scorers()] == [
            "deterministic",
            "deterministic",
            "budget",
            "judge",
        ]

    def test_inherit_scorers_false(self, project: Path) -> None:
        case = load_suite(project / "evals" / "refunds.yaml").cases[1]
        assert [s.type for s in case.scorers] == ["contains"]
        assert case.input == "plain string input"

    def test_load_suites_from_config(self, project: Path) -> None:
        suites = load_suites(load_config(project / "evalsentry.yaml", env={}))
        assert [len(s.cases) for s in suites] == [2]

    def test_unknown_rubric(self, project: Path) -> None:
        write(
            project / "evals" / "refunds.yaml", REFUNDS.replace("rubric: empathy", "rubric: tone")
        )
        with pytest.raises(ConfigError, match="'tone' is not defined"):
            load_suite(project / "evals" / "refunds.yaml")

    def test_inline_rubric_text(self, project: Path) -> None:
        text = REFUNDS.replace("rubric: empathy", "rubric_text: Is the reply polite?")
        write(project / "evals" / "refunds.yaml", text)
        judge = load_suite(project / "evals" / "refunds.yaml").cases[0].scorers[2]
        assert isinstance(judge, JudgeSpec)
        assert judge.rubric == "Is the reply polite?"
        assert judge.label == "judge"

    def test_case_without_scorers(self, project: Path) -> None:
        text = REFUNDS.replace(
            "        scorers:\n          - type: contains\n            values: [refund]\n", ""
        )
        write(project / "evals" / "refunds.yaml", text)
        with pytest.raises(ConfigError, match="refund-own-scorers-only"):
            load_suite(project / "evals" / "refunds.yaml")

    def test_unknown_scorer_type(self, project: Path) -> None:
        write(
            project / "evals" / "refunds.yaml", REFUNDS.replace("type: json_match", "type: fuzzy")
        )
        with pytest.raises(ConfigError, match="refund-late"):
            load_suite(project / "evals" / "refunds.yaml")

    def test_invalid_schema_file(self, project: Path) -> None:
        (project / "schemas" / "triage.json").write_text('{"type": "nonsense"}')
        with pytest.raises(ConfigError, match="invalid JSON Schema"):
            load_suite(project / "evals" / "refunds.yaml")

    def test_duplicate_ids_across_suites(self, project: Path) -> None:
        write(project / "evals" / "other.yaml", REFUNDS.replace("suite: refunds", "suite: other"))
        write(project / "evalsentry.yaml", MINIMAL_CONFIG + "      - path: evals/other.yaml\n")
        with pytest.raises(ConfigError, match="duplicate case ids across suites: refund-late"):
            load_suites(load_config(project / "evalsentry.yaml", env={}))

    def test_bad_case_id(self, project: Path) -> None:
        write(
            project / "evals" / "refunds.yaml", REFUNDS.replace("id: refund-late", "id: has space")
        )
        with pytest.raises(ConfigError, match="id"):
            load_suite(project / "evals" / "refunds.yaml")
