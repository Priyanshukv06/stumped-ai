"""
Evaluation harness — Phase 1: RUN.

Loads the golden dataset, calls run_agent() once per question (fresh,
independent history — no cross-question contamination), and saves the raw
agent output for every question to a timestamped JSON file under
evaluation/results/.

Scoring (execution accuracy against BigQuery + LLM-as-judge faithfulness)
happens in a separate pass (score_eval.py) that reads this run's output —
keeping "run the agent" and "score the results" as independent, rerunnable
steps. This matters because the judge/scoring logic will change more often
than the (expensive, LLM-call-heavy) act of actually running the agent.

Usage:
    conda run -n ipl_stats python evaluation/run_eval.py
    conda run -n ipl_stats python evaluation/run_eval.py --sample 5
    conda run -n ipl_stats python evaluation/run_eval.py --category batting
    conda run -n ipl_stats python evaluation/run_eval.py --ids Q001,Q013,Q040
"""
import argparse
import json
import os
import sys
import time
import webbrowser

# ── Suppress browser auto-opening for eval runs ──
# execute_plot_code (in ipl_agent/agent.py) unconditionally calls webbrowser.open()
# on every successful plot. Running the full golden set would pop ~40+ browser tabs.
# This is an eval-harness-only concern, so we neutralize it here rather than adding
# an env-var branch to the production tool code.
webbrowser.open = lambda *args, **kwargs: False

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ipl_agent.agent import run_agent  # noqa: E402  (must come after the webbrowser patch)

EVAL_DIR = os.path.dirname(__file__)
DATASET_PATH = os.path.join(EVAL_DIR, "golden_dataset.json")
RESULTS_DIR = os.path.join(EVAL_DIR, "results")


def load_dataset():
    with open(DATASET_PATH, encoding="utf-8") as f:
        return json.load(f)


def filter_dataset(dataset, args):
    items = dataset
    if args.ids:
        wanted = set(x.strip().upper() for x in args.ids.split(","))
        items = [q for q in items if q["id"] in wanted]
    if args.category:
        items = [q for q in items if q["category"] == args.category]
    if args.difficulty:
        items = [q for q in items if q["difficulty"] == args.difficulty]
    if args.sample:
        items = items[: args.sample]
    return items


def run_one(question: dict) -> dict:
    """Runs a single golden question through run_agent() with fresh (empty) history
    and returns a result record combining the question metadata with the agent's
    actual output. Never raises — failures are captured as a result record too, so
    one bad question doesn't kill the whole eval run."""
    started = time.time()
    try:
        response = run_agent(question["question"], [])
        error = None
    except Exception as e:
        response = {
            "answer": "", "plot_path": "", "sql_queries": [],
            "plot_code": "", "csv_path": "", "route": "error",
        }
        error = str(e)
    elapsed = time.time() - started

    return {
        "id": question["id"],
        "question": question["question"],
        "category": question["category"],
        "difficulty": question["difficulty"],
        "expected_route": question["expected_route"],
        "expects_plot": question["expects_plot"],
        "actual_route": response.get("route", ""),
        "answer": response.get("answer", ""),
        "sql_queries": response.get("sql_queries", []),
        "csv_path": response.get("csv_path", ""),
        "plot_path": response.get("plot_path", ""),
        "plot_code": response.get("plot_code", ""),
        "elapsed_seconds": round(elapsed, 2),
        "run_error": error,
    }


def main():
    parser = argparse.ArgumentParser(description="Run the golden dataset through the live agent and save raw outputs.")
    parser.add_argument("--sample", type=int, default=None, help="Only run the first N questions (after other filters).")
    parser.add_argument("--category", type=str, default=None, help="Only run questions in this category.")
    parser.add_argument("--difficulty", type=str, default=None, help="Only run questions of this difficulty.")
    parser.add_argument("--ids", type=str, default=None, help="Comma-separated question IDs to run, e.g. Q001,Q013.")
    parser.add_argument("--out", type=str, default=None, help="Output file path. Defaults to a timestamped file under evaluation/results/.")
    parser.add_argument("--resume", action="store_true", help="Resume an existing --out file, skipping completed question IDs.")
    args = parser.parse_args()

    dataset = load_dataset()
    items = filter_dataset(dataset, args)

    if not items:
        print("No questions matched the given filters. Nothing to run.")
        return

    print(f"Running {len(items)}/{len(dataset)} golden questions through run_agent()...\n")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    if args.out:
        out_path = args.out
    else:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(RESULTS_DIR, f"run_{timestamp}.json")

    results = []
    if args.resume:
        if not args.out:
            parser.error("--resume requires --out")
        if os.path.exists(out_path):
            with open(out_path, encoding="utf-8") as f:
                results = json.load(f)
        expected = {item["id"]: item["question"] for item in items}
        if any(record["id"] not in expected or record["question"] != expected[record["id"]] for record in results):
            parser.error("existing --out file does not match the selected golden questions")
    completed = {record["id"] for record in results}

    for i, question in enumerate(items, start=1):
        if question["id"] in completed:
            print(f"[{i}/{len(items)}] {question['id']}: already completed; skipping")
            continue
        print(f"[{i}/{len(items)}] {question['id']}: {question['question']}")
        record = run_one(question)
        status = record["run_error"] or f"route={record['actual_route']}, {record['elapsed_seconds']}s"
        print(f"    -> {status}")
        results.append(record)
        # Checkpoint after every costly live question so quota exhaustion or an
        # interrupted process does not discard earlier responses.
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        temp_path = out_path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        os.replace(temp_path, out_path)

    n_errors = sum(1 for r in results if r["run_error"])
    print(f"\nDone. {len(results)} questions run, {n_errors} run-time errors.")
    print(f"Raw results saved to: {out_path}")
    print("Next: run score_eval.py against this file to compute execution accuracy and judge scores.")


if __name__ == "__main__":
    main()
