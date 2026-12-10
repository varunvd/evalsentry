# Demo: support-ticket triage

Triage for Quillbase, a made-up notes and documents app. Every customer, ticket, invoice number and reply in this folder is synthetic.

| Path | What it is |
|---|---|
| [`evalsentry.yaml`](evalsentry.yaml) | The config: providers, judge, prompts, suites, thresholds |
| [`prompts/triage_v1.md`](prompts/triage_v1.md) | The current prompt: the baseline |
| [`prompts/triage_v2.md`](prompts/triage_v2.md) | The proposed change that looks like an improvement and isn't |
| [`schemas/triage.json`](schemas/triage.json) | JSON Schema for the model's answer |
| [`evals/`](evals/) | Four suites, 40 cases |
| [`labels/judge_labels.yaml`](labels/judge_labels.yaml) | Replies labelled pass or fail by a person, for the judge check |
| [`evalsentry.baseline.json`](evalsentry.baseline.json) | v1's results, saved as the baseline |
| `.evalsentry/cache/` | The recorded responses, so everything replays without a model |

## Replay (no key, no cost)

From the repository root:

```bash
uv run evalsentry run -c demo/evalsentry.yaml -p v1 -p v2=demo/prompts/triage_v2.md --offline
uv run evalsentry compare -c demo/evalsentry.yaml
```

## Re-record

The recordings were made through Claude Code on a Claude subscription (provider `claude-code`), 3 samples per case. Anything not in the cache is a live call, so changing a prompt, a case input or a model records new responses and keeps the rest.

- **On a Claude subscription:** sign the CLI in with `claude auth login` (choose your Claude account, not the Console) and run without `--offline`.
- **On the API:** set both `provider.name` and `judge.provider` to `anthropic`, then `ant auth login` or set `ANTHROPIC_API_KEY`. Recording both prompts is about 300 calls to Claude Sonnet 5.5: the subscription recording came to $0.90 at API prices, so expect around $1–2.

After recording v1, save it as the baseline with `uv run evalsentry baseline update -c demo/evalsentry.yaml`.
