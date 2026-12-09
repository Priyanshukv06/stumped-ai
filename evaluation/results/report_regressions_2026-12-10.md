# Evaluation report

Source: `evaluation\results\scored_regressions_2026-12-10.json`

## Summary

- Total questions: 11 (11 SQL/DATA, 0 trivia/guardrail)
- Run-time errors: 0

## Headline metrics

| Metric | Value |
|---|---|
| Routing accuracy | 100.0% |
| SQL generation rate | 100.0% |
| SQL validity rate (executes without error) | 100.0% |
| **SQL execution accuracy (Spider/BIRD-style)** | **100.0%** |
| Expected plots generated | 100.0% (2 expected) |

## LLM-as-judge (prose faithfulness) — see CALIBRATION.md before over-trusting these

- Questions judged: 11 (judge infra errors: 0)
- Average faithfulness (1-5): 4.27
- Average completeness (1-5, **low confidence** — see CALIBRATION.md Finding 4): 4.64
- Hallucination rate: 0.0% (known false-positive tendency — see CALIBRATION.md)

## Breakdown by category

| Category | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |
|---|---|---|---|---|
| batting | 5 | 100.0% | 100.0% | 4.6 |
| bowling | 3 | 100.0% | 100.0% | 3.67 |
| records | 2 | 100.0% | 100.0% | 4.0 |
| team | 1 | 100.0% | 100.0% | 5.0 |

## Breakdown by difficulty

| Difficulty | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |
|---|---|---|---|---|
| easy | 3 | 100.0% | 100.0% | 4.33 |
| hard | 4 | 100.0% | 100.0% | 4.5 |
| medium | 4 | 100.0% | 100.0% | 4.0 |

## Failures (reproduce with `run_eval.py --ids Q0XX,Q0YY`)

- Routing mismatches: none
- SQL generated but invalid (execution error): none
- SQL valid but wrong result: none
- No SQL generated for a DATA question: none
- Expected plot missing: none
- Chart renderer errors: none
- Judge flagged possible hallucination: none
- Run-time errors: none

## Interpretation

These 11 questions were selected because the earlier independent pass failed
them or marked an equivalent result shape wrong. The 11/11 result verifies
those fixes on live services; it is a focused regression result, not an
unbiased estimate of performance on new questions.
