# Evaluation report

Source: `evaluation\results\scored_final_single_2026-12-10.json`

## Summary

- Total questions: 50 (45 SQL/DATA, 5 trivia/guardrail)
- Run-time errors: 0

## Headline metrics

| Metric | Value |
|---|---|
| Routing accuracy | 100.0% |
| SQL generation rate | 100.0% |
| SQL validity rate (executes without error) | 100.0% |
| **SQL execution accuracy (Spider/BIRD-style)** | **91.1%** |
| Expected plots generated | 100.0% (9 expected) |

## LLM-as-judge (prose faithfulness) — see CALIBRATION.md before over-trusting these

- Questions judged: 45 (judge infra errors: 0)
- Average faithfulness (1-5): 4.53
- Average completeness (1-5, **low confidence** — see CALIBRATION.md Finding 4): 4.64
- Hallucination rate: 4.4% (known false-positive tendency — see CALIBRATION.md)

## Breakdown by category

| Category | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |
|---|---|---|---|---|
| batting | 19 | 100.0% | 89.5% | 4.53 |
| bowling | 11 | 100.0% | 90.9% | 4.82 |
| guardrail | 2 | 100.0% | None% | None |
| records | 6 | 100.0% | 83.3% | 3.33 |
| team | 9 | 100.0% | 100.0% | 5.0 |
| trivia | 3 | 100.0% | None% | None |

## Breakdown by difficulty

| Difficulty | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |
|---|---|---|---|---|
| easy | 20 | 100.0% | 94.1% | 4.29 |
| hard | 9 | 100.0% | 87.5% | 4.5 |
| medium | 21 | 100.0% | 90.0% | 4.75 |

## Failures (reproduce with `run_eval.py --ids Q0XX,Q0YY`)

- Routing mismatches: none
- SQL generated but invalid (execution error): none
- SQL valid but wrong result: Q010, Q024, Q035, Q050
- No SQL generated for a DATA question: none
- Expected plot missing: none
- Chart renderer errors: none
- Judge flagged possible hallucination: Q035, Q050
- Run-time errors: none

## Interpretation

This is an independent pass after the provider-history and first SQL-guidance
fixes. Every data question produced executable SQL, and every expected chart
rendered. Q010 returned a top-five list for a single-leader question; Q024
counted tied bowling records instead of returning their figures; Q035 added
extras to a total that already includes extras; Q050 restricted a whole
title-winning season to matches the team won. These four result errors are
real and remain in the 41/45 headline. Narrow follow-up fixes were made
after this pass and are verified separately.

Q036's SQL correctly filtered `wickets = 10` for completed innings but did
not project that constant column. The scorer initially marked it wrong
because the reference included `wickets`; it was rescored with the revised
comparator, which accepts an omitted numeric column only when the executed
SQL explicitly fixes it to the reference value. The negative comparator
case is covered by a regression check.
