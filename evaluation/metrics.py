"""
Evaluation harness — Phase 3: METRICS (aggregation & reporting).

Reads a score_eval.py output file (per-question execution accuracy + judge
scores) and produces an aggregate report: headline numbers, a breakdown by
category and difficulty, and the list of failing question IDs so a failure
can be reproduced with:
    conda run -n ipl_stats python evaluation/run_eval.py --ids Q0XX

Signal weighting follows evaluation/CALIBRATION.md's findings — not every
score is treated with equal confidence:
  - sql_valid / sql_correct / route_correct are High-reliability signals
    (see CALIBRATION.md Findings 1-2) and are the headline numbers.
  - judge faithfulness / hallucinated are Moderate-reliability (Finding 3-4):
    reported, but flagged as needing occasional manual review, not treated
    as ground truth on their own.
  - judge completeness is explicitly the LEAST calibrated signal found during
    testing (Finding 4) and is reported for visibility only — it is excluded
    from the headline "pass rate" style numbers.

Usage:
    conda run -n ipl_stats python evaluation/metrics.py evaluation/results/scored_XXXX.json
    conda run -n ipl_stats python evaluation/metrics.py evaluation/results/scored_XXXX.json --out evaluation/results/metrics_XXXX.json --md evaluation/results/report_XXXX.md
"""
import argparse
import json
import os
from collections import defaultdict


def _pct(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(100.0 * numerator / denominator, 1)


def _avg(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    if not values:
        return None
    return round(sum(values) / len(values), 2)


def _display_pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value}%"


def compute_metrics(scored: list[dict]) -> dict:
    total = len(scored)
    sql_questions = [e for e in scored if e.get("is_sql_question")]
    non_sql_questions = [e for e in scored if not e.get("is_sql_question")]
    plot_questions = [e for e in scored if e.get("expects_plot")]
    plots_generated = sum(1 for e in plot_questions if e.get("plot_path"))

    # ── Headline: routing ──
    route_correct_count = sum(1 for e in scored if e.get("route_correct"))

    # ── Headline: SQL execution pipeline (High-reliability per CALIBRATION.md) ──
    sql_generated_count = sum(1 for e in sql_questions if e.get("sql_generated"))
    sql_valid_count = sum(1 for e in sql_questions if e.get("sql_valid"))
    sql_correct_count = sum(1 for e in sql_questions if e.get("sql_correct"))

    # ── Judge scores (Moderate reliability; completeness = lowest, per Finding 4) ──
    judged = [e for e in sql_questions if e.get("judge") and not e["judge"].get("judge_error")]
    judge_errors = [e for e in sql_questions if e.get("judge") and e["judge"].get("judge_error")]
    faithfulness_scores = [e["judge"]["faithfulness"] for e in judged if e["judge"].get("faithfulness") is not None]
    completeness_scores = [e["judge"]["completeness"] for e in judged if e["judge"].get("completeness") is not None]
    hallucinated_count = sum(1 for e in judged if e["judge"].get("hallucinated") is True)

    # ── Breakdown by category / difficulty ──
    def _breakdown(key: str) -> dict:
        groups = defaultdict(list)
        for e in scored:
            groups[e.get(key, "unknown")].append(e)
        out = {}
        for group_name, items in sorted(groups.items()):
            sql_items = [e for e in items if e.get("is_sql_question")]
            out[group_name] = {
                "count": len(items),
                "route_accuracy_pct": _pct(sum(1 for e in items if e.get("route_correct")), len(items)),
                "sql_execution_accuracy_pct": _pct(
                    sum(1 for e in sql_items if e.get("sql_correct")), len(sql_items)
                ) if sql_items else None,
                "avg_faithfulness": _avg([
                    e["judge"]["faithfulness"] for e in sql_items
                    if e.get("judge") and not e["judge"].get("judge_error") and e["judge"].get("faithfulness") is not None
                ]) if sql_items else None,
            }
        return out

    # ── Failure lists (for reproduction) ──
    routing_failures = [e["id"] for e in scored if not e.get("route_correct")]
    sql_invalid_failures = [e["id"] for e in sql_questions if e.get("sql_generated") and not e.get("sql_valid")]
    sql_wrong_failures = [e["id"] for e in sql_questions if e.get("sql_valid") and not e.get("sql_correct")]
    no_sql_failures = [e["id"] for e in sql_questions if not e.get("sql_generated")]
    hallucination_flags = [e["id"] for e in judged if e["judge"].get("hallucinated") is True]
    run_errors = [e["id"] for e in scored if e.get("run_error")]

    return {
        "summary": {
            "total_questions": total,
            "sql_questions": len(sql_questions),
            "non_sql_questions": len(non_sql_questions),
            "plot_expected_questions": len(plot_questions),
            "run_errors": len(run_errors),
        },
        "headline": {
            "routing_accuracy_pct": _pct(route_correct_count, total),
            "sql_generation_rate_pct": _pct(sql_generated_count, len(sql_questions)) if sql_questions else None,
            "sql_validity_rate_pct": _pct(sql_valid_count, len(sql_questions)) if sql_questions else None,
            "sql_execution_accuracy_pct": _pct(sql_correct_count, len(sql_questions)) if sql_questions else None,
            "plot_generation_rate_pct": _pct(plots_generated, len(plot_questions)) if plot_questions else None,
        },
        "judge_scores": {
            "note": "See evaluation/CALIBRATION.md — faithfulness/hallucinated are moderate-reliability signals; "
                    "completeness is the least-calibrated judge signal found during testing and should not be "
                    "treated as authoritative on its own.",
            "questions_judged": len(judged),
            "judge_infrastructure_errors": len(judge_errors),
            "avg_faithfulness": _avg(faithfulness_scores),
            "avg_completeness_low_confidence": _avg(completeness_scores),
            "hallucination_rate_pct": _pct(hallucinated_count, len(judged)) if judged else None,
        },
        "breakdown_by_category": _breakdown("category"),
        "breakdown_by_difficulty": _breakdown("difficulty"),
        "failures": {
            "routing_mismatches": routing_failures,
            "sql_generated_but_invalid": sql_invalid_failures,
            "sql_valid_but_wrong_result": sql_wrong_failures,
            "no_sql_generated_for_data_question": no_sql_failures,
            "expected_plot_missing": [e["id"] for e in plot_questions if not e.get("plot_path")],
            "chart_errors": [e["id"] for e in scored if e.get("plot_error")],
            "judge_flagged_hallucination": hallucination_flags,
            "run_errors": run_errors,
        },
    }


def format_markdown_report(metrics: dict, source_file: str) -> str:
    s = metrics["summary"]
    h = metrics["headline"]
    j = metrics["judge_scores"]

    lines = [
        "# Evaluation report",
        "",
        f"Source: `{source_file}`",
        "",
        "## Summary",
        "",
        f"- Total questions: {s['total_questions']} ({s['sql_questions']} SQL/DATA, {s['non_sql_questions']} trivia/guardrail)",
        f"- Run-time errors: {s['run_errors']}",
        "",
        "## Headline metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Routing accuracy | {_display_pct(h['routing_accuracy_pct'])} |",
        f"| SQL generation rate | {_display_pct(h['sql_generation_rate_pct'])} |",
        f"| SQL validity rate (executes without error) | {_display_pct(h['sql_validity_rate_pct'])} |",
        f"| **SQL execution accuracy (Spider/BIRD-style)** | **{_display_pct(h['sql_execution_accuracy_pct'])}** |",
        f"| Expected plots generated | {_display_pct(h['plot_generation_rate_pct'])} ({s['plot_expected_questions']} expected) |",
        "",
        "## LLM-as-judge (prose faithfulness) — see CALIBRATION.md before over-trusting these",
        "",
        f"- Questions judged: {j['questions_judged']} (judge infra errors: {j['judge_infrastructure_errors']})",
        f"- Average faithfulness (1-5): {j['avg_faithfulness']}",
        f"- Average completeness (1-5, **low confidence** — see CALIBRATION.md Finding 4): {j['avg_completeness_low_confidence']}",
        f"- Hallucination rate: {j['hallucination_rate_pct']}% (known false-positive tendency — see CALIBRATION.md)",
        "",
        "## Breakdown by category",
        "",
        "| Category | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |",
        "|---|---|---|---|---|",
    ]
    for name, stats in metrics["breakdown_by_category"].items():
        lines.append(
            f"| {name} | {stats['count']} | {_display_pct(stats['route_accuracy_pct'])} | "
            f"{_display_pct(stats['sql_execution_accuracy_pct'])} | {stats['avg_faithfulness'] if stats['avg_faithfulness'] is not None else 'N/A'} |"
        )

    lines += [
        "",
        "## Breakdown by difficulty",
        "",
        "| Difficulty | Count | Routing acc. | SQL exec. acc. | Avg faithfulness |",
        "|---|---|---|---|---|",
    ]
    for name, stats in metrics["breakdown_by_difficulty"].items():
        lines.append(
            f"| {name} | {stats['count']} | {_display_pct(stats['route_accuracy_pct'])} | "
            f"{_display_pct(stats['sql_execution_accuracy_pct'])} | {stats['avg_faithfulness'] if stats['avg_faithfulness'] is not None else 'N/A'} |"
        )

    f = metrics["failures"]
    lines += [
        "",
        "## Failures (reproduce with `run_eval.py --ids Q0XX,Q0YY`)",
        "",
        f"- Routing mismatches: {', '.join(f['routing_mismatches']) or 'none'}",
        f"- SQL generated but invalid (execution error): {', '.join(f['sql_generated_but_invalid']) or 'none'}",
        f"- SQL valid but wrong result: {', '.join(f['sql_valid_but_wrong_result']) or 'none'}",
        f"- No SQL generated for a DATA question: {', '.join(f['no_sql_generated_for_data_question']) or 'none'}",
        f"- Expected plot missing: {', '.join(f['expected_plot_missing']) or 'none'}",
        f"- Chart renderer errors: {', '.join(f['chart_errors']) or 'none'}",
        f"- Judge flagged possible hallucination: {', '.join(f['judge_flagged_hallucination']) or 'none'}",
        f"- Run-time errors: {', '.join(f['run_errors']) or 'none'}",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Aggregate a score_eval.py output file into headline metrics + a report.")
    parser.add_argument("scored_file", type=str, help="Path to the score_eval.py output JSON file.")
    parser.add_argument("--out", type=str, default=None, help="Output path for the metrics JSON. Defaults to <scored_file> with 'metrics_' prefix.")
    parser.add_argument("--md", type=str, default=None, help="Output path for a readable markdown report. Defaults to <scored_file> with 'report_' prefix and .md extension.")
    args = parser.parse_args()

    with open(args.scored_file, encoding="utf-8") as f:
        scored = json.load(f)

    metrics = compute_metrics(scored)

    base_dir = os.path.dirname(args.scored_file)
    base_name = os.path.basename(args.scored_file)

    out_path = args.out or os.path.join(base_dir, f"metrics_{base_name}")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    md_path = args.md or os.path.join(base_dir, f"report_{os.path.splitext(base_name)[0]}.md")
    report = format_markdown_report(metrics, args.scored_file)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(report)
    print(f"\nMetrics JSON saved to: {out_path}")
    print(f"Markdown report saved to: {md_path}")


if __name__ == "__main__":
    main()
