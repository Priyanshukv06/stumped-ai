"""
Evaluation harness — Phase 2: SCORE (execution accuracy + LLM-as-judge faithfulness).

Reads a run_eval.py output file (raw agent responses per golden question) and
scores each SQL-bearing question on two independent axes:

  A) Execution accuracy (Spider/BIRD-style): instead of comparing SQL text
     (many different SQL strings can be equally correct), we execute the
     agent's generated SQL against BigQuery and compare the RESULT SET to
     the golden dataset's pre-captured reference_result. Three separate
     signals are tracked, because collapsing them into one number hides
     where things actually break:
       1. sql_generated — did the agent produce any SQL at all?
       2. sql_valid     — did that SQL execute without error against BigQuery?
       3. sql_correct   — did the (valid) result set match the reference?

  B) Prose faithfulness (LLM-as-judge, judge.py): the agent's final text
     ANSWER might faithfully or unfaithfully summarize the SQL result — this
     is a different failure mode from (A) and is judged independently, using
     a fixed local Ollama model as an impartial fact-checker against the
     golden reference_result.

Result-set comparison (A) uses SUBSET semantics per row, not exact-shape
matching: column names and row order are allowed to differ (e.g. the agent
aliasing `batter` as `player` is fine), AND the agent's row is allowed to
carry EXTRA columns beyond what the minimal reference query selected (e.g.
reference asks for just `strike_rate`, agent's SQL also returns the
`total_runs`/`total_balls` it computed that ratio from — that's a superset,
not a mismatch). A reference row matches an actual row if every value in the
reference row is present somewhere in the actual row. This was calibrated
against real agent output (see evaluation/CALIBRATION.md) after an earlier,
stricter exact-match version produced false "WRONG" verdicts on several
correct answers that simply included legitimate extra context columns.

Usage:
    conda run -n ipl_stats python evaluation/score_eval.py evaluation/results/run_XXXX.json
    conda run -n ipl_stats python evaluation/score_eval.py evaluation/results/run_XXXX.json --out evaluation/results/scored_XXXX.json
"""
import argparse
import json
import os
import re
import sys

from dotenv import load_dotenv
from google.cloud import bigquery

sys.path.insert(0, os.path.dirname(__file__))
from judge import judge_answer  # noqa: E402

EVAL_DIR = os.path.dirname(__file__)
DATASET_PATH = os.path.join(EVAL_DIR, "golden_dataset.json")

env_path = os.path.join(EVAL_DIR, "..", ".env")
load_dotenv(env_path)
local_service_account = os.path.join(EVAL_DIR, "..", "service-account", "service-account.json")
if os.path.exists(local_service_account) and not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = local_service_account

PROJECT_ID = os.getenv("GCP_PROJECT_ID", "adk-mini-project")
DATASET_ID = os.getenv("GCP_DATASET_ID", "ipl_stats")


def _normalize_value(v):
    """Normalize a single cell value for tolerant comparison:
    - round floats to 2 decimals (agent SQL may compute e.g. strike rate with
      slightly different precision/rounding than the reference query)
    - stringify + lowercase everything else (so 'V Kohli' == 'v kohli', and
      int 190 == float 190.0 after the float branch handles numerics first)
    """
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        try:
            return round(float(v), 2)
        except (TypeError, ValueError):
            return v
    return str(v).strip().lower()


IDENTIFIER_KEYS = frozenset({"match_id", "key"})
# Internal DB row keys (e.g. Cricsheet's match_id). These are never meaningfully
# "reported" by a prose answer or by a Text-to-SQL agent unless the question
# specifically asks about a match — they're citations, not facts to verbalize.
# Excluding them from the required-value comparison avoids penalizing an agent
# for correctly answering "what's the highest total" without also selecting
# the internal row id the reference query happened to include for provenance.
#
# NOTE on values already present in the question text: calibration (Q015 —
# "What was Royal Challengers Bangalore's highest team total...") surfaced a
# case where the reference query happens to also select `batting_team` for
# readability, but the agent's narrower (still fully correct) SQL just
# computes MAX(runs) since the team is already named in the question. That
# case is intentionally NOT special-cased here to avoid a comparator that
# quietly grows more exceptions than logic — it's flagged as a known,
# accepted false-WRONG in CALIBRATION.md instead, and the LLM-judge score
# (which does read the prose answer) is the correct signal to trust for it.


def _row_value_set(row: dict, exclude_keys: frozenset = frozenset()) -> frozenset:
    """Represents a row as an order-independent SET of normalized values
    (column NAMES dropped intentionally — see module docstring), optionally
    excluding specific column names (case-insensitive) before extracting values."""
    return frozenset(
        _normalize_value(v)
        for k, v in row.items()
        if k.strip().lower() not in exclude_keys
    )


def _row_contains(actual_row: dict, reference_row: dict, question: str = "", sql: str = "") -> bool:
    """True if the reference row and actual row "agree" despite possibly
    selecting a different set of columns. Calibration against real agent
    output (evaluation/CALIBRATION.md) surfaced patterns that all need to
    pass here, none of which represent an actual wrong answer:
      1. Agent selects MORE columns than the reference (e.g. reference asks for
         just `strike_rate`, agent's SQL also returns the `total_runs`/
         `total_balls` it computed that from).
      2. Agent selects FEWER columns where the "missing" reference value is an
         internal identifier (match_id, Key) — never meaningfully verbalized.
      3. Agent selects a DIFFERENT superset (e.g. reference has
         `bowler, wickets, runs_conceded, match_id`; agent's SQL has
         `bowler, bowling_team, wickets, runs_conceded, season, ..., inning`).
      4. Agent selects FEWER columns where the "missing" reference value is a
         named entity (team, season, player) ALREADY STATED IN THE QUESTION
         TEXT — e.g. "Who won the IPL final in 2019?" only needs `winner` in
         the result; `team1`/`team2` in the reference row are context the
         question already supplies, not new information from the SQL result.
         Showed up on ~10/45 golden questions during calibration (any
         reference row with 3+ columns), so handled structurally here.
    Rule: every reference value must appear in the actual row's values,
    UNLESS it's an internal identifier, already appears in the question, or
    is a numeric column explicitly fixed to that value by the SQL filter."""
    act_values = _row_value_set(actual_row)
    question_lower = question.lower()

    for ref_key, raw_value in reference_row.items():
        if ref_key.strip().lower() in IDENTIFIER_KEYS:
            continue
        ref_value = _normalize_value(raw_value)
        if ref_value in act_values:
            continue
        if isinstance(ref_value, str) and ref_value in question_lower:
            continue
        if isinstance(ref_value, (int, float)) and re.search(
            rf"\b(?:\w+\.)?{re.escape(ref_key)}\s*=\s*{re.escape(str(raw_value))}\b",
            sql, re.IGNORECASE,
        ):
            continue  # SQL explicitly fixes this omitted output column.
        return False
    return True


def _wide_long_match(reference: list, actual: list) -> bool:
    """Accept a two-column category/value result equivalent to one wide row."""
    if len(reference) != 1 or len(actual) < 2:
        return False
    expected = reference[0]
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
               for value in expected.values()):
        return False
    remaining = dict(expected)
    for row in actual:
        categories = [value for value in row.values() if isinstance(value, str)]
        measures = [value for value in row.values()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)]
        if len(categories) != 1 or len(measures) != 1:
            return False
        label_tokens = set(re.findall(r"[a-z0-9]+", categories[0].lower()))
        matches = [key for key in remaining
                   if label_tokens and label_tokens.issubset(
                       set(re.findall(r"[a-z0-9]+", key.lower())))]
        if len(matches) != 1 or _normalize_value(measures[0]) != _normalize_value(remaining[matches[0]]):
            return False
        remaining.pop(matches[0])
    return not remaining


def result_sets_match(reference: list, actual: list, question: str = "", sql: str = "") -> tuple[bool, str]:
    """Compares two result sets (list of row-dicts): each reference row must be
    matched by SOME actual row via _row_contains (see its docstring for the
    exact matching rule and the real-world patterns it was calibrated against).
    Row order is ignored. A one-row wide aggregate also matches equivalent
    category/value rows when the labels and numeric values align uniquely.
    Returns (matched, reason)."""
    if reference is None:
        return False, "no reference result available"
    if actual is None:
        return False, "no actual result available"

    if len(reference) != len(actual):
        if _wide_long_match(reference, actual):
            return True, "match (equivalent category/value rows and wide aggregate)"
        # Different row COUNTS is still a hard mismatch — e.g. "top 5" returning 3
        # rows, or a single-row aggregate returning multiple rows, is a real error
        # regardless of how lenient we are about extra columns.
        return False, f"row count mismatch (reference={len(reference)}, actual={len(actual)})"

    # Bipartite matching: each reference row must be matched to a DISTINCT actual
    # row (so duplicate reference rows can't all be satisfied by one lucky actual
    # row). Greedy matching is sufficient here since result sets are small (<=20).
    unmatched_actual = list(actual)
    unmatched_reference = []
    for ref_row in reference:
        match_idx = next(
            (i for i, act_row in enumerate(unmatched_actual) if _row_contains(act_row, ref_row, question, sql)),
            None,
        )
        if match_idx is not None:
            unmatched_actual.pop(match_idx)
        else:
            unmatched_reference.append(ref_row)

    if not unmatched_reference:
        return True, "match (actual may include additional columns beyond the reference query)"

    return False, f"{len(unmatched_reference)} reference row(s) had no matching actual row"


def execute_sql(client: bigquery.Client, sql: str) -> tuple[list | None, str | None]:
    """Executes SQL against BigQuery. Returns (rows_as_dicts, error_message)."""
    try:
        job_config = bigquery.QueryJobConfig(maximum_bytes_billed=500_000_000)
        df = client.query(sql, job_config=job_config, timeout=60).to_dataframe()
        records = df.to_dict(orient="records")
        clean = []
        for r in records:
            row = {}
            for k, v in r.items():
                if hasattr(v, "item"):
                    v = v.item()
                # NaN is not valid JSON (json.dump emits a non-standard literal for it).
                # A SUM()/AVG() over zero matching rows returns SQL NULL -> pandas NaN,
                # which correctly means "no data", so we normalize it to None.
                if isinstance(v, float) and v != v:  # NaN != NaN is the standard check
                    v = None
                row[k] = v
            clean.append(row)
        return clean, None
    except Exception as e:
        return None, str(e)[:500]


def score_run(run_results: list, golden_by_id: dict, client: bigquery.Client) -> list:
    scored = []
    for record in run_results:
        qid = record["id"]
        golden = golden_by_id.get(qid)
        if golden is None:
            print(f"[{qid}] WARNING: not found in golden dataset, skipping.")
            continue

        entry = dict(record)  # copy forward everything run_eval.py captured
        entry["route_correct"] = (record["actual_route"] == golden["expected_route"])

        has_reference_sql = bool(golden.get("reference_sql"))
        entry["is_sql_question"] = has_reference_sql

        if not has_reference_sql:
            # trivia / guardrail question — no execution accuracy AND no judge
            # score applies here, since there's no reference_result (ground
            # truth data) to fact-check the prose answer against.
            entry["sql_generated"] = None
            entry["sql_valid"] = None
            entry["sql_correct"] = None
            entry["sql_error"] = None
            entry["match_reason"] = None
            entry["judge"] = None
            scored.append(entry)
            continue

        agent_sqls = record.get("sql_queries") or []
        entry["sql_generated"] = len(agent_sqls) > 0

        if not agent_sqls:
            entry["sql_valid"] = False
            entry["sql_correct"] = False
            entry["sql_error"] = "Agent produced no SQL for a DATA question."
            entry["match_reason"] = "no SQL generated"
            scored.append(entry)
            continue

        # Score against the LAST SQL query the agent executed (its final answer's basis).
        last_sql = agent_sqls[-1]
        actual_result, error = execute_sql(client, last_sql)

        if error:
            entry["sql_valid"] = False
            entry["sql_correct"] = False
            entry["sql_error"] = error
            entry["match_reason"] = "SQL execution failed"
        else:
            entry["sql_valid"] = True
            entry["sql_error"] = None
            matched, reason = result_sets_match(golden.get("reference_result"), actual_result, record["question"], last_sql)
            entry["sql_correct"] = matched
            entry["match_reason"] = reason
            entry["actual_result_preview"] = actual_result[:5]

        # Judge the prose ANSWER for faithfulness against the golden reference_result
        # (ground truth), independent of whether the agent's own SQL got it right —
        # a wrong SQL result faithfully reported is a different failure mode than a
        # correct SQL result hallucinated on top of in the final answer.
        entry["judge"] = judge_answer(
            question=record["question"],
            reference_result=golden.get("reference_result"),
            answer=record.get("answer", ""),
        )

        scored.append(entry)

    return scored


def main():
    parser = argparse.ArgumentParser(description="Score a run_eval.py output file for execution accuracy.")
    parser.add_argument("run_file", type=str, help="Path to the run_eval.py output JSON file.")
    parser.add_argument("--out", type=str, default=None, help="Output path for scored results. Defaults to <run_file> with 'scored_' prefix.")
    parser.add_argument("--resume", action="store_true", help="Resume an existing scored --out file, skipping completed question IDs.")
    parser.add_argument("--retry-judge-errors", action="store_true",
                        help="With --resume, retry only failed local judge calls without rerunning BigQuery.")
    args = parser.parse_args()
    if args.retry_judge_errors and not args.resume:
        parser.error("--retry-judge-errors requires --resume")

    with open(args.run_file, encoding="utf-8") as f:
        run_results = json.load(f)

    with open(DATASET_PATH, encoding="utf-8") as f:
        golden_dataset = json.load(f)
    golden_by_id = {q["id"]: q for q in golden_dataset}

    if args.out:
        out_path = args.out
    else:
        base_dir = os.path.dirname(args.run_file)
        base_name = os.path.basename(args.run_file)
        out_path = os.path.join(base_dir, f"scored_{base_name}")

    if args.resume and os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            scored = json.load(f)
        run_ids = {record["id"] for record in run_results}
        if any(entry["id"] not in run_ids for entry in scored):
            parser.error("existing --out file contains IDs absent from the run file")
    else:
        scored = []
    completed = {entry["id"] for entry in scored}
    if args.retry_judge_errors and completed != {record["id"] for record in run_results}:
        parser.error("--retry-judge-errors requires a fully scored output file")
    client = None if args.retry_judge_errors else bigquery.Client(project=PROJECT_ID)

    if args.retry_judge_errors:
        for entry in scored:
            if not entry.get("is_sql_question") or not (entry.get("judge") or {}).get("judge_error"):
                continue
            golden = golden_by_id[entry["id"]]
            entry["judge"] = judge_answer(question=entry["question"],
                                           reference_result=golden.get("reference_result"),
                                           answer=entry.get("answer", ""))
            temp_path = out_path + ".tmp"
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(scored, f, indent=2, ensure_ascii=False)
            os.replace(temp_path, out_path)

    print(f"Scoring {len(run_results)} results from {args.run_file}...\n")
    for record in run_results:
        if record["id"] in completed:
            continue
        scored.extend(score_run([record], golden_by_id, client))
        # BigQuery + judge passes can be slow; preserve every finished score.
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        temp_path = out_path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(scored, f, indent=2, ensure_ascii=False)
        os.replace(temp_path, out_path)

    scored_by_id = {entry["id"]: entry for entry in scored}
    scored = [scored_by_id[record["id"]] for record in run_results if record["id"] in scored_by_id]

    for entry in scored:
        if entry["is_sql_question"]:
            sql_status = "CORRECT" if entry["sql_correct"] else f"WRONG ({entry['match_reason']})"
            judge = entry.get("judge") or {}
            if judge.get("judge_error"):
                judge_status = f"judge_error={judge['judge_error'][:40]}"
            else:
                judge_status = f"faithfulness={judge.get('faithfulness')}/5, hallucinated={judge.get('hallucinated')}"
            status = f"{sql_status} | {judge_status}"
        else:
            status = f"route={'OK' if entry['route_correct'] else 'MISMATCH'}"
        print(f"[{entry['id']}] {status} — {entry['question'][:60]}")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(scored, f, indent=2, ensure_ascii=False)

    print(f"\nScored results saved to: {out_path}")


if __name__ == "__main__":
    main()
