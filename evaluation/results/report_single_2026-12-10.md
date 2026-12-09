# Evaluation report

Source: `evaluation\results\scored_single_2026-12-10.json`

## Summary

- Total questions: 50 (45 SQL/DATA, 5 trivia/guardrail)
- Run-time errors: 0

## Headline metrics

| Metric | Value |
|---|---|
| Routing accuracy | 100.0% |
| SQL generation rate | 86.7% |
| SQL validity rate (executes without error) | 86.7% |
| **SQL execution accuracy (Spider/BIRD-style)** | **77.8%** |
| Expected plots generated | 100.0% (9 expected) |

## LLM-as-judge (prose faithfulness) — see CALIBRATION.md before over-trusting these

- Questions judged: 39 (judge infra errors: 0)
- Average faithfulness (1-5): 4.36
- Average completeness (1-5, **low confidence** — see CALIBRATION.md Finding 4): 4.33
- Hallucination rate: 10.3% (known false-positive tendency — see CALIBRATION.md)

## Breakdown by category

| Category | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |
|---|---|---|---|---|
| batting | 19 | 100.0% | 73.7% | 4.27 |
| bowling | 11 | 100.0% | 72.7% | 4.4 |
| guardrail | 2 | 100.0% | None% | None |
| records | 6 | 100.0% | 66.7% | 3.4 |
| team | 9 | 100.0% | 100.0% | 5.0 |
| trivia | 3 | 100.0% | None% | None |

## Breakdown by difficulty

| Difficulty | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |
|---|---|---|---|---|
| easy | 20 | 100.0% | 82.4% | 4.47 |
| hard | 9 | 100.0% | 50.0% | 3.8 |
| medium | 21 | 100.0% | 85.0% | 4.42 |

## Failures (reproduce with `run_eval.py --ids Q0XX,Q0YY`)

- Routing mismatches: none
- SQL generated but invalid (execution error): none
- SQL valid but wrong result: Q022, Q023, Q036, Q050
- No SQL generated for a DATA question: Q004, Q009, Q013, Q016, Q025, Q035
- Expected plot missing: none
- Chart renderer errors: none
- Judge flagged possible hallucination: Q022, Q023, Q036, Q050
- Run-time errors: none

## Interpretation

This was a fresh, independent pass before the December 10 provider-history
and SQL prompt fixes. Six data questions stopped before SQL because Groq
rate limits and Gemini tool-history validation exhausted the configured
fallback path. Four produced valid SQL with incorrect result sets. Q032's
two-row category/value result was equivalent to the one-row reference and
was rescored with the revised shape-aware comparator. The 11 affected cases
were rerun separately after fixes; their result is in
`report_regressions_2026-12-10.md`. Do not combine these reports into a
single-pass 100% score.
