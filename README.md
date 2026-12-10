# evalsentry

**Catches LLM quality regressions in pull requests, before your users do.**

> **A prompt change is a code change. Test it like one, and only fail the build when the drop is real.**

A one-line edit to a prompt can quietly break a feature. Nothing crashes, the demo still looks fine, and the problem shows up weeks later in customer tickets. Teams that do test their prompts usually run a few examples by hand, or compare one run's average with another's. That second approach fails the other way: language models answer differently every time, so the average moves on its own and the check cries wolf until people stop trusting it.

evalsentry treats an LLM feature the way unit tests treat code. You write test cases in YAML. It runs them against your prompts and models several times each, scores the answers (cheap checks first, an LLM judge last), and compares the results with a baseline saved in the repository. In a pull request it posts the results as a comment and fails the check, but **only when a suite got worse by more than the run-to-run noise.** Every verdict comes with its evidence: the interval, the cases that moved, each answer and each scorer's reason.

The demo is a support-ticket triage feature for a fictional app. All data is synthetic.

## How it works

```mermaid
flowchart LR
    T[Test cases<br/>YAML suites] --> M[Run matrix<br/>prompts × models × cases<br/>× N samples]
    M --> C[(Response cache<br/>committed to the repo)]
    M --> S[Scorers<br/>deterministic → budget → judge]
    S --> B{Baseline comparison<br/>per suite, with a<br/>confidence interval}
    J[Human-labelled<br/>examples] --> A{Judge agreement<br/>κ ≥ 0.6?}
    A -- yes --> S
    A -- no: judge is advisory --> B
    B --> P[PR comment<br/>+ HTML report]
    B --> G{Gate}
    G -- a suite regressed --> X[❌ check fails]
    G -- within the noise --> OK[✅ check passes]
```

1. **Test cases** live in YAML files, one file per suite. Each case has an input, what a good answer looks like, and the scorers that decide.
2. **The run matrix** runs every prompt version against every model, several times per case, concurrently and under a rate limit. Each response is cached by a hash of everything that determines it (provider, model, settings, prompt, input and sample number). Committing the cache means CI replays it with no API key and no cost.
3. **Scorers run cheapest first:** exact and JSON-field matches, JSON Schema validity, regular expressions, must-contain and must-not-contain lists, and numeric tolerance; then cost and latency budgets; then an LLM judge with a written rubric. The judge is skipped when a cheaper check has already failed the answer.
4. **The judge earns its vote.** Before its scores can fail a build, it grades examples that people have labelled pass or fail, and its agreement with them is measured. A judge that agrees too rarely is reported but does not gate.
5. **The comparison** works per suite. For each suite it estimates how much the score changed and how far that change could be explained by noise. A suite **regresses** only when the whole confidence interval sits below the threshold (5 points by default). Cost and latency are checked the same way.
6. **The pull request** gets one comment, updated on every push, and the check fails on a regression. An HTML report with every answer and every scorer's reason is attached to the run.

Every model call is logged with its token counts, cost and latency.

## Quick start

You need [uv](https://docs.astral.sh/uv/). No API key: the demo replays recorded responses.

```bash
git clone https://github.com/varunvd/evalsentry && cd evalsentry
uv run evalsentry run -c demo/evalsentry.yaml -p v1 -p v2=demo/prompts/triage_v2.md
uv run evalsentry compare -c demo/evalsentry.yaml
```

The first command runs both prompt versions against the 40 demo cases, 3 samples each, from the recorded responses. The second compares each with the saved baseline: v1 matches it, v2 has regressed, and the command exits with status 1, as it would in CI. Then:

```bash
uv run evalsentry report -c demo/evalsentry.yaml    # writes evalsentry-report.html
```

### Using it on your own project

```bash
uv add --dev git+https://github.com/varunvd/evalsentry   # not on PyPI yet
cp .env.example .env          # set ANTHROPIC_API_KEY, or sign in with `ant auth login`
uv run evalsentry validate    # checks evalsentry.yaml and every suite file
uv run evalsentry run         # calls the model for anything not cached
uv run evalsentry baseline update   # on main, once you're happy with a run
```

[`demo/`](demo/) is a complete example: a [config](demo/evalsentry.yaml), [prompts](demo/prompts/), [suites](demo/evals/), a [JSON Schema](demo/schemas/triage.json) and [judge labels](demo/labels/judge_labels.yaml). To gate pull requests, add the action to a workflow (see [`.github/workflows/evalsentry.yml`](.github/workflows/evalsentry.yml)):

```yaml
- uses: varunvd/evalsentry@main
  env:
    ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
```

| Command | What it does |
|---|---|
| `evalsentry validate` | Loads the config and every suite, and reports what will run |
| `evalsentry run` | Runs the matrix; `-p name` or `-p name=path` picks prompts, `-m` models, `-s` suites, `-n` samples, `--offline` replays only |
| `evalsentry compare` | Compares the latest run with the baseline; exits 1 on a regression, 3 if the run is incomplete |
| `evalsentry baseline update` | Saves the latest run as the baseline (refuses incomplete runs) |
| `evalsentry report` | Writes the HTML report, and with `--markdown` the PR comment |
| `evalsentry judge-check` | Measures how often the judge agrees with the human labels |

## The demo: a prompt change that looks like an improvement

The feature triages support tickets for Quillbase, a made-up notes app. For each ticket the model returns JSON with a category, a priority, the customer's sentiment, whether to escalate to the escalations team, fields copied from the ticket (invoice number, amount, currency, error code, number of people affected), and a first reply.

| Suite | Cases | What it checks |
|---|--:|---|
| `classification` | 12 | Category and priority of routine tickets |
| `extraction` | 10 | Fields copied exactly, including when other numbers are there to confuse |
| `escalation` | 10 | Who goes to the escalations team, and whether the reply takes the problem seriously (LLM judge). Two upset customers must *not* be escalated, so over-escalating costs points too |
| `replies` | 8 | Support policy: refunds only within 14 days, no fix dates, never claim a problem is solved, never ask for a password |

[v2 of the prompt](demo/prompts/triage_v2.md) is the kind of change that passes code review. Its diff asks for shorter, warmer replies and cuts escalation "noise" by escalating only when the customer asks for a manager or mentions a lawyer. It is also **19% cheaper and 12% faster.** It quietly stops escalating account takeovers, data loss, outages, chargeback threats and leaked salary data, and it tells customers who are about to leave that "everything is under control".

| Suite | v1 (baseline) | v2 | Change | 95% interval | Verdict |
|---|--:|--:|--:|--:|---|
| `classification` | 100.0% | 98.6% | −1.4 | −4.8 … +0.3 | ⚪ unchanged |
| `escalation` | 89.4% | 61.3% | **−28.1** | −28.9 … −27.2 | 🔴 regressed |
| `extraction` | 100.0% | 96.7% | −3.3 | −5.4 … +0.7 | 🟡 inconclusive |
| `replies` | 100.0% | 99.0% | −1.0 | −3.6 … +0.2 | ⚪ unchanged |

evalsentry blocks v2 because of one suite and leaves the others alone. In the escalation suite, 8 of 10 cases got worse: six lost their escalation in every sample, and on two more the judge failed replies like *"We're on it and everything is under control"* sent to a customer threatening to cancel. The pass rate fell from 87% to 10%.

The responses were recorded with Claude Sonnet 5.5 (`claude-sonnet-5-5`), 3 samples per case, and are committed in [`demo/.evalsentry/cache/`](demo/.evalsentry/cache/), so these numbers are reproducible. CI replays them on every push and checks that v2 is still caught.

## Telling a real drop from noise

Run the same prompt twice and the scores differ. A check that fails whenever the average drops will fail about half the time when nothing changed (see the table below), so evalsentry asks a narrower question: **is this drop bigger than what the noise alone would produce, and big enough to matter?**

1. **Every case runs several times** (3 in the demo; 5 by default). One sample per case is refused: with one sample, noise is invisible.
2. **For each case**, the change is the difference between its average score now and in the baseline. **For a suite**, it's the average of those changes, so every case counts equally, however many scorers it has.
3. **The interval comes from resampling.** For each case, evalsentry redraws its baseline samples and its new samples at random (with replacement) and recomputes the suite's change, 10,000 times. The middle 95% of those results is the interval: how far the change could plausibly move from noise alone. With few samples, resampling understates the spread, so the interval is widened by √(k/(k−1)).
4. **The verdict reads the interval against a threshold** (`min_effect`, 5 points by default):

| Verdict | When | Fails the check? |
|---|---|---|
| 🔴 regressed | the whole interval is below −5 points | yes |
| 🟢 improved | the whole interval is above +5 points | no |
| ⚪ unchanged | the whole interval is within ±5 points | no |
| 🟡 inconclusive | the interval crosses ±5 points: the data can't tell | no, and it says so |

### A worked example from the demo

Under v2, one extraction case (`ext-canadian-dollars`) failed 2 of its 3 samples: the model added a field the schema doesn't allow. That case went from 100% to 67%, and with ten cases in the suite, the suite's average dropped **3.3 points**.

A check that compares averages would block the pull request here. evalsentry resampled that suite 10,000 times and got an interval from **−5.4 to +0.7** points. That range includes zero (it could be noise) and also reaches past −5 (it could be a real problem). The verdict is **inconclusive**: the build doesn't fail on it, and the HTML report shows the case and the three answers so a person can look. Running more samples of that suite (`-s extraction -n 10`) would settle it.

The escalation suite is the opposite. Its interval, **−28.9 to −27.2**, is narrow because v1 and v2 each answered those tickets consistently, and the whole of it is far below −5. That is a regression by any reading, and it fails the check.

### How often the gate fires

Simulated suites of ten cases where the truth is known (each case is a coin with a fixed pass rate; 400 runs per cell). Generated by [`scripts/simulate_power.py`](scripts/simulate_power.py):

| Scenario | 3 samples | 5 samples | 10 samples | Naive gate (5 samples) |
|---|--:|--:|--:|--:|
| Nothing changed (stable suite) | 0% | 0% | 0% | 44% |
| Nothing changed (flaky suite) | 1% | 0% | 0% | 45% |
| 3 of 10 cases break (stable suite) | 80% | 93% | 100% | 100% |
| 3 of 10 cases break (flaky suite) | 57% | 72% | 95% | 100% |
| Every case 3 points worse (real, but small) | 3% | 2% | 1% | 66% |

The naive gate ("fail if the average dropped") catches everything and fails nearly half of all unchanged runs. evalsentry almost never fails a run where nothing changed, and its power comes from samples: **with flaky cases, use 5–10 samples.** The demo uses 3 to keep the recording small; its regression is large enough that 3 is plenty.

## Can the judge be trusted?

An LLM judge is another model with its own errors, so evalsentry measures it before letting it gate. The judge grades replies that people have labelled pass or fail, and evalsentry reports how often they agree, along with **Cohen's kappa**, which corrects for agreement by chance. Raw agreement flatters a judge: one that passes everything agrees 90% of the time on a set where 90% of replies are good, and its kappa is 0.

A rubric's judge scores count toward the gate only with at least 10 labelled examples, both passes and fails among them, and κ ≥ 0.6. Otherwise the judge's scores are shown as advisory and left out of the gated score on both sides of the comparison.

**In the demo**, the `reply_tone` judge (Claude Sonnet 5.5) was checked against [15 labelled replies](demo/labels/judge_labels.yaml), 8 pass and 7 fail, several of them deliberately borderline. The labels were drafted for the demo and are still awaiting the maintainer's review, so treat this number as a demonstration of the method:

| Rubric | Examples | Agreement | κ | Judge too lenient | Judge too strict | Gates? |
|---|--:|--:|--:|--:|--:|---|
| `reply_tone` | 15 | 86.7% | 0.74 | 0 | 2 | yes |

Both disagreements are replies people passed and the judge scored 2 out of 5: it is stricter than the labels, never more lenient. For a gate that is the safer way to be wrong, and 15 examples is a small sample: the next step for a real project would be more labels, with the kappa re-checked whenever the rubric or the judge model changes (`evalsentry judge-check`).

## Design decisions

**Gate per suite, not on the overall average.** v2 dropped the escalation suite by 28 points, but the average over all 40 cases fell by only 8.5, because the other three suites barely moved. A small suite that breaks badly is diluted in the average. The suites are where a team decides what must not get worse, so the gate checks each one.

**Fail only when the whole interval is past the threshold.** A softer rule ("the interval excludes zero and the drop is at least 5 points") catches more, but in simulation it also failed about 3% of unchanged suites, and a pull request is checked against several suites at once, so those false alarms add up. A gate that cries wolf gets switched off. evalsentry prefers *inconclusive*, which is reported but does not fail the build, and is honest about it.

**Each case counts once, and resampling stays within cases.** The question is "did this change make these cases worse?", not "how will the model do on all possible tickets?" Resampling each case's own samples measures exactly the noise between runs. It says nothing about tickets the suite doesn't contain; only more cases can fix that.

**Cheapest scorers first.** Deterministic checks are free, fast and give the same verdict every time. The judge costs a model call, so it runs last and is skipped when the answer has already failed. Its score then counts as 0, because a reply with the wrong escalation flag isn't a good reply.

**A word list can't read a sentence.** The demo first guarded against "never claim the outage is over" with a list of phrases like "is resolved". The model's best answers said *"I can't confirm that the outage is resolved"*, and the check failed them. It now looks for an actual claim ("Yes… resolved", "is back up"). Simple checks catch the obvious breaks; anything that needs understanding goes to the judge.

**Recordings are committed, and offline is strict.** Responses are content-addressed, so a recording can only be replayed for exactly the request that produced it. In offline mode a missing recording is an error, never a silent live call. That makes CI free, reproducible and safe to run on forks without secrets.

**Missing data never passes.** A refusal or a truncated answer is scored as a failure. A call that errors after retries leaves the sample unscored, marks the run incomplete and fails the check (exit 3) rather than quietly comparing fewer samples.

**Providers sit behind one small interface.** Two are included: the Anthropic API (the default) and Claude Code, which runs `claude -p` so evals can run on a Claude subscription instead of paid API calls. The demo was recorded through the latter. That path removes `ANTHROPIC_API_KEY` from the child process so it can never bill by accident, refuses answers from a different model than the one requested, and reports cost as "at API prices, not billed". Adding OpenAI or Gemini means one class with an async `complete` method. The judge's provider and model are configured separately from the model under test.

## Limits

- **The demo was recorded through Claude Code, not the bare API.** The prompt replaces Claude Code's own system prompt and no tools are loaded, but Claude Code still chooses some request settings itself. Switch both providers in [`demo/evalsentry.yaml`](demo/evalsentry.yaml) to `anthropic` to record with an API key.
- **3 samples per case is the minimum that works.** It's enough for the demo's large regression, but flaky suites need 5–10 (see the table above).
- **Results are about these cases.** The interval accounts for run-to-run noise, not for tickets the suite doesn't contain.
- **The judge check rests on 15 draft labels for one rubric.** That's enough to show the method, not to certify a judge for production.
- **Cost thresholds are relative** (median cost per sample, +20% by default); there is no absolute budget for a whole run.
- **Only Anthropic models are wired up.** Pricing is built in for current Claude models; others need `register_price`.

## Project layout

```
src/evalsentry/
  cli.py              validate, run, compare, baseline update, report, judge-check
  config.py           evalsentry.yaml, with environment overrides
  cases.py            suites and test cases
  prompts.py          prompt files (system and user parts, {{placeholders}})
  scorers/            deterministic, budget and judge scorer definitions
  runner.py           the run matrix: concurrency, samples, scoring
  gateway.py          cache → rate limit → provider, with a call log
  cache.py            content-addressed response cache
  providers/          interface, Anthropic API, Claude Code, pricing
  judge.py            LLM-as-judge with a rubric and structured output
  agreement.py        judge vs human labels: agreement and Cohen's kappa
  stats.py            stratified bootstrap, verdicts, Wilson intervals
  compare.py          baseline comparison and the gate
  report/             terminal tables, PR comment (Markdown), HTML report
demo/                 the triage demo: config, prompts, suites, labels, recordings, baseline
action.yml            the GitHub Action
scripts/              the power simulation behind the table above
tests/                unit and integration tests (statistics checked on simulated data)
```

## Development

```bash
uv sync
uv run pytest            # no network or API key needed
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

MIT licensed. See [LICENSE](LICENSE).
