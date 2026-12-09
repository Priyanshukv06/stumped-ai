# Evaluation report

Source: `evaluation\results\scored_final_fixes_2026-12-10.json`

## Summary

- Total questions: 4 (4 SQL/DATA, 0 trivia/guardrail)
- Run-time errors: 0

## Headline metrics

| Metric | Value |
|---|---|
| Routing accuracy | 100.0% |
| SQL generation rate | 100.0% |
| SQL validity rate (executes without error) | 100.0% |
| **SQL execution accuracy (Spider/BIRD-style)** | **100.0%** |
| Expected plots generated | N/A (0 expected) |

## LLM-as-judge (prose faithfulness) — see CALIBRATION.md before over-trusting these

- Questions judged: 4 (judge infra errors: 0)
- Average faithfulness (1-5): 4.25
- Average completeness (1-5, **low confidence** — see CALIBRATION.md Finding 4): 4.0
- Hallucination rate: 0.0% (known false-positive tendency — see CALIBRATION.md)

## Breakdown by category

| Category | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |
|---|---|---|---|---|
| batting | 2 | 100.0% | 100.0% | 4.5 |
| bowling | 1 | 100.0% | 100.0% | 5.0 |
| records | 1 | 100.0% | 100.0% | 3.0 |

## Breakdown by difficulty

| Difficulty | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |
|---|---|---|---|---|
| easy | 1 | 100.0% | 100.0% | 3.0 |
| hard | 1 | 100.0% | 100.0% | 5.0 |
| medium | 2 | 100.0% | 100.0% | 4.5 |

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

These four questions were selected because they failed the preceding
independent 50-question run. Each passed live after the SQL scope check,
record-figure guidance, and team-total double-counting guardrail were added.
This targeted 4/4 result verifies those fixes; it is not a third independent
50-question score.
