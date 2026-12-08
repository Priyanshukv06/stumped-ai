# Evaluation report

Source: `evaluation/results/full_scored.json`

## Summary

- Total questions: 50 (45 SQL/DATA, 5 trivia/guardrail)
- Run-time errors: 0

## Headline metrics

| Metric | Value |
|---|---|
| Routing accuracy | 100.0% |
| SQL generation rate | 77.8% |
| SQL validity rate (executes without error) | 77.8% |
| **SQL execution accuracy (Spider/BIRD-style)** | **73.3%** |

## LLM-as-judge (prose faithfulness) — see CALIBRATION.md before over-trusting these

- Questions judged: 35 (judge infra errors: 0)
- Average faithfulness (1-5): 4.51
- Average completeness (1-5, **low confidence** — see CALIBRATION.md Finding 4): 4.54
- Hallucination rate: 8.6% (known false-positive tendency — see CALIBRATION.md)

## Breakdown by category

| Category | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |
|---|---|---|---|---|
| batting | 19 | 100.0% | 84.2% | 4.35 |
| bowling | 11 | 100.0% | 90.9% | 4.8 |
| guardrail | 2 | 100.0% | None% | None |
| records | 6 | 100.0% | 50.0% | 3.67 |
| team | 9 | 100.0% | 44.4% | 5.0 |
| trivia | 3 | 100.0% | None% | None |

## Breakdown by difficulty

| Difficulty | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |
|---|---|---|---|---|
| easy | 20 | 100.0% | 82.4% | 4.73 |
| hard | 9 | 100.0% | 62.5% | 3.67 |
| medium | 21 | 100.0% | 70.0% | 4.64 |

## Failures (reproduce with `run_eval.py --ids Q0XX,Q0YY`)

- Routing mismatches: none
- SQL generated but invalid (execution error): none
- SQL valid but wrong result: Q015, Q029
- No SQL generated for a DATA question: Q031, Q032, Q034, Q035, Q036, Q040, Q041, Q042, Q044, Q050
- Judge flagged possible hallucination: Q015, Q016, Q038
- Run-time errors: none
