# Evaluation harness

A from-scratch evaluation pipeline for the IPL Stats GenAI agent, built to
replace "I tested it manually" with a reproducible, three-phase measurement:

1. **Run** (`run_eval.py`) — sends each question in the golden dataset
   through the real `run_agent()` entry point (no shortcuts, no mocking),
   captures the SQL it generated, the final prose answer, and which route
   (DATA / TRIVIA / blocked) it took.
2. **Score** (`score_eval.py`) — for DATA questions, re-executes the agent's
   SQL against BigQuery and compares the result to a pre-verified reference
   answer (Spider/BIRD-style *execution accuracy*, not brittle SQL-string
   matching). Also runs an LLM-as-judge pass (`judge.py`) to check whether
   the agent's prose answer faithfully reports what the data actually says.
3. **Aggregate** (`metrics.py`) — rolls everything up into headline numbers,
   a category/difficulty breakdown, and a reproducible failure list.

## Quick start

```powershell
# 1. Run the full 50-question golden set through the live agent
conda run -n ipl_stats python evaluation/run_eval.py --out evaluation/results/run.json

# 2. Score it (execution accuracy + LLM-as-judge faithfulness)
# Start the installed Ollama service first; its qwen2.5:7b-instruct model is required.
conda run -n ipl_stats python evaluation/score_eval.py evaluation/results/run.json --out evaluation/results/scored.json

# 3. Get the aggregate report
conda run -n ipl_stats python evaluation/metrics.py evaluation/results/scored.json
```

`run_eval.py` checkpoints the output after every question. If a run is
interrupted, repeat the first command with `--resume` and the same `--out`
path; completed question IDs are skipped. `score_eval.py` also checkpoints
each score and accepts `--resume` with its original `--out` path. Run the local regression checks with
`python -m evaluation.test_regressions`.
If Ollama was temporarily unavailable, start it and rerun scoring with
`--resume --retry-judge-errors` to fill only failed judge calls without
re-executing SQL.

Each step writes a JSON file consumed by the next, so any step can be
re-run independently — e.g. re-score an old run after fixing the judge
prompt, without re-running the (slow, LLM-call-heavy) agent.

### Useful filters for `run_eval.py`

```powershell
--sample 5                        # first 5 questions only (fast iteration)
--category batting                # only one category
--difficulty hard                  # only one difficulty
--ids "Q001,Q013,Q040"            # specific question IDs (quote in PowerShell)
--out path/to/file.json            # custom output path
```

## Files

| File | Purpose |
|---|---|
| `golden_dataset.json` | 50 hand-curated questions, each with a verified reference SQL query and its actual captured BigQuery result. Trivia/guardrail questions have `reference_sql: null` by design — they test routing/blocking, not SQL. |
| `dataset_stats.py` | Prints category/difficulty/route distribution for the locked dataset. |
| `run_eval.py` | Phase 1 — runs the golden set through the live agent, no scoring. |
| `score_eval.py` | Phase 2 — execution-accuracy scoring + LLM-as-judge faithfulness scoring. |
| `judge.py` | The LLM-as-judge module. Uses a FIXED local model (`qwen2.5:7b-instruct` via Ollama) — deliberately not the same multi-provider router the agent uses, so judging is reproducible and free of rate limits. Run `judge.py --smoke-test` to sanity-check it against 3 hand-written cases. |
| `metrics.py` | Phase 3 — aggregates a scored file into headline metrics, per-category/difficulty breakdowns, and a markdown report. |
| `CALIBRATION.md` | **Read this before trusting any number this harness produces.** Documents every miscalibration found (in the scorer AND the judge) against real agent output, how they were fixed, what's still a known limitation, and real production bugs this harness surfaced along the way. |
| `results/` | Raw run/scored/metrics JSON is gitignored; selected Markdown reports are committed as point-in-time evidence. |

## Why three separate phases instead of one script

Running the agent is slow and uses real LLM API quota (each question is
several tool-calling round trips). Scoring re-queries BigQuery and runs a
local model, so it may consume cloud query quota and compute time. Splitting
the phases means you can:
- Re-score a run after fixing a bug in the scorer, without re-running the agent.
- Re-run `metrics.py` on an old scored file to regenerate the report in a new format.
- Diff two scored files from different days to track regressions over time.

## Why execution accuracy instead of comparing SQL text

Many different SQL queries can correctly answer the same question (different
joins, aliases, extra descriptive columns). Comparing generated SQL against
a reference SQL string would produce constant false failures. Instead, both
queries are actually executed against BigQuery and their RESULT SETS are
compared — this is the standard approach used by the Spider and BIRD
text-to-SQL benchmarks. See `CALIBRATION.md` for how this comparison was
tuned against real agent output (it's genuinely tricky to get right).

## Why a local LLM judge instead of routing through the agent's own model pool

The agent's `RoutedChatModel` fails over across 33 models/5 cloud providers
depending on rate limits at call time — using it as the judge too would mean
a DIFFERENT model grades the answer on every run, making eval results
non-reproducible, and risks a model grading its own family's output. The
judge is a single, fixed, local model (Ollama) instead: free, no rate limits,
same weights every time.
