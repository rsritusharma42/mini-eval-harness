# mini-eval-harness

A small, dependency-free Python tool that runs a set of prompts through a language model
and grades the replies with transparent, rule-based checks. It writes a per-problem results
file and a Markdown report that shows where the model went wrong.

It's built for the day-to-day work of LLM evaluation: checking a model against a problem
set, re-grading replies you already have, and catching broken reference answers before they
reach a dataset.

---

## Why rule-based grading

LLM-as-judge grading is flexible, but it is also another model whose mistakes you have to
audit. For problems with a checkable answer (a number, a word, a format rule), plain rules
are faster, free and reproducible: the same reply always gets the same grade, and every
grade comes with a note explaining it.

## What it does

```
problems.jsonl ──► backend ──► reply ──► checks ──► results.jsonl + report.md
                  reference          numeric · exact · exact_raw
                  file               contains · regex · not_regex
                  anthropic          max_words · line_count
                  ollama
```

| Backend | What it is for |
|---|---|
| `reference` | Answers every problem with its own reference answer. A healthy problem set scores 100%; anything less means a reference answer fails its own checks. |
| `file` | Grades replies you already have, from a JSONL file of `{"id", "response"}` lines (for example, copied from a chat interface). No API key needed. |
| `anthropic` | Calls Claude through the official `anthropic` Python SDK. |
| `ollama` | Calls a local open model through [Ollama](https://ollama.com). Free, runs offline. |

## Quick start

Requires Python 3.10 or newer. The core tool uses only the standard library.

```bash
git clone https://github.com/rsritusharma42/mini-eval-harness
cd mini-eval-harness

# 1. Sanity-check a problem set (should print 4/4 passed)
python -m evalharness run --data examples/sample.jsonl --backend reference

# 2. Grade replies you already have
python -m evalharness run --data examples/sample.jsonl --backend file \
    --responses examples/sample-responses.jsonl

# 3. Run a local model with Ollama
python -m evalharness run --data examples/sample.jsonl --backend ollama --model llama3.2

# 4. Run Claude (needs an Anthropic API key or `ant auth login`)
pip install anthropic
python -m evalharness run --data examples/sample.jsonl --backend anthropic --effort medium
```

Each run writes `results.jsonl` (one line per problem: the reply, the extracted final answer,
pass or fail, and a note for every check) and `report.md` (pass rate by category, then
every failure with the reason). Use `--out` and `--report` to change the file names, and
`--limit N` to try the first few problems only.

**Claude runs:** the default model is `claude-opus-5-5`; use `--model` to pick another.
By default the request allows a server-side fallback: if the requested model declines a
prompt, another Claude model can answer it. The model that actually replied is recorded
in `served_by`, and the report warns when replies came from more than one model. Pass
`--no-fallback` to measure the requested model only.

## Problem format

One JSON object per line:

```json
{"id": "rt-002", "category": "arithmetic",
 "prompt": "A car travels 60 km at 30 km/h and then another 60 km at 60 km/h. What is its average speed for the whole trip, in km/h?",
 "answer": "40", "final_answer": true, "checks": [{"type": "numeric"}]}
```

| Field | Meaning |
|---|---|
| `id`, `prompt`, `answer`, `checks` | Required. `answer` is the reference answer, or a full reference reply when `final_answer` is false. |
| `final_answer` | Default `true`: the model is asked to end with `Final answer: <answer>`, and answer checks read that line. Set `false` for format and instruction-following tasks, where checks read the whole reply and no instruction is added. |
| `accept` | Other spellings that count as correct for `exact`, e.g. `["the suitcase"]`. |
| `category` | Used to group the report. |

| Check | Passes when |
|---|---|
| `numeric` | The final answer (or, if there is none, the last number in the reply) equals `answer`. Handles fractions, decimals, commas and units. Optional `tolerance` (default 0.001). |
| `exact` | The final answer matches `answer` or an `accept` entry, ignoring case, spacing, Markdown and a trailing full stop. |
| `exact_raw` | The whole reply, trimmed, is exactly `value`. |
| `contains` | Every string in `values` appears in the reply (case-insensitive). |
| `regex` / `not_regex` | `pattern` is found / not found. Optional `flags`: `i`, `m`, `s`. |
| `max_words` | The reply has at most `value` words. |
| `line_count` | The reply has exactly `value` non-empty lines. |

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover answer extraction, every check type, all offline backends and the report.

## Related

- [llm-reasoning-traps](https://github.com/rsritusharma42/llm-reasoning-traps): a problem set
  written for this harness.
- [llm-eval-rubrics](https://github.com/rsritusharma42/llm-eval-rubrics): rubrics for the
  open-ended replies that rules can't grade.

## License

MIT. See [LICENSE](LICENSE).
