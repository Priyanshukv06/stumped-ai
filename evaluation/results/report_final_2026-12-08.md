# Evaluation report

This is a composite post-fix result: the first live 50-question run plus ten
targeted live reruns after fixes, re-scored against three corrected golden
references. Raw run/scored JSON stays local and is gitignored. Repeat the
published harness for an independent single-pass measurement. The sole judge
hallucination flag (Q005) was a manual-review false positive; see
`evaluation/CALIBRATION.md`.

Source: `evaluation\results\scored_final_2026-12-08.json`

## Summary

- Total questions: 50 (45 SQL/DATA, 5 trivia/guardrail)
- Run-time errors: 0

## Headline metrics

| Metric | Value |
|---|---|
| Routing accuracy | 100.0% |
| SQL generation rate | 100.0% |
| SQL validity rate (executes without error) | 100.0% |
| **SQL execution accuracy (Spider/BIRD-style)** | **100.0%** |
| Expected plots generated | 100.0% (9 expected) |

## LLM-as-judge (prose faithfulness) — see CALIBRATION.md before over-trusting these

- Questions judged: 45 (judge infra errors: 0)
- Average faithfulness (1-5): 4.69
- Average completeness (1-5, **low confidence** — see CALIBRATION.md Finding 4): 4.69
- Hallucination rate: 2.2% (known false-positive tendency — see CALIBRATION.md)

## Breakdown by category

| Category | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |
|---|---|---|---|---|
| batting | 19 | 100.0% | 100.0% | 4.79 |
| bowling | 11 | 100.0% | 100.0% | 4.82 |
| guardrail | 2 | 100.0% | None% | None |
| records | 6 | 100.0% | 100.0% | 3.67 |
| team | 9 | 100.0% | 100.0% | 5.0 |
| trivia | 3 | 100.0% | None% | None |

## Breakdown by difficulty

| Difficulty | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |
|---|---|---|---|---|
| easy | 20 | 100.0% | 100.0% | 4.53 |
| hard | 9 | 100.0% | 100.0% | 4.75 |
| medium | 21 | 100.0% | 100.0% | 4.8 |

## Failures (reproduce with `run_eval.py --ids Q0XX,Q0YY`)

- Routing mismatches: none
- SQL generated but invalid (execution error): none
- SQL valid but wrong result: none
- No SQL generated for a DATA question: none
- Expected plot missing: none
- Judge flagged possible hallucination: Q005
- Run-time errors: none
