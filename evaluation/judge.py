"""
Evaluation harness — LLM-as-judge for prose faithfulness scoring.

Execution accuracy (score_eval.py) verifies the SQL got the right ROWS. It
says nothing about whether the agent's natural-language ANSWER faithfully
reports those rows, or invents/drops facts while summarizing them. That's a
free-text judgment call, so it needs a judge model rather than a string/value
comparison.

This module is deliberately a SEPARATE, FIXED model from the agent under
test:
  - The agent's own LLM calls go through RoutedChatModel, which fails over
    across ~33 models/5 cloud providers depending on rate limits at call
    time. Using that same router as the judge would make eval RESULTS
    non-reproducible (a different judge model on every rerun) and would risk
    a model grading its own family's output.
  - Instead, the judge is a single fixed local model (qwen2.5:7b-instruct,
    served by Ollama at http://localhost:11434) via its own lightweight
    OpenAI-compatible client. No rate limits, no cost, no cross-run drift —
    the same weights answer every question, every time you run the eval.

Rubric: given the question, the ground-truth reference result (the actual
BigQuery rows — not the agent's own SQL output, to avoid the judge trusting
a possibly-wrong self-report), and the agent's prose answer, the judge scores:
  - faithfulness (1-5): are the claims in the answer supported by the data?
  - hallucination (bool): does the answer state any fact NOT present in / not
    derivable from the reference data?
  - completeness (1-5): does the answer actually address the question asked?
with a short justification for each, so scores are auditable rather than a
bare number.

Usage (standalone):
    conda run -n ipl_stats python evaluation/judge.py --smoke-test
"""
import json
import os
import re
import urllib.request
import urllib.error

OLLAMA_URL = os.environ.get("JUDGE_OLLAMA_URL", "http://localhost:11434/v1/chat/completions")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen2.5:7b-instruct")
JUDGE_TIMEOUT_SECONDS = 60

JUDGE_SYSTEM_PROMPT = """You are a strict, impartial fact-checker for an IPL cricket statistics assistant.
You will be given:
1. A user's QUESTION.
2. REFERENCE DATA — a MINIMAL set of correct rows retrieved from the database, sufficient to answer
   the question. This is ground truth for the facts it contains, but it is NOT necessarily the ONLY
   correct data available — the real system may have queried additional real columns (like season,
   match date, or innings number) that are not shown in this REFERENCE DATA. Do NOT treat "not present
   in REFERENCE DATA" as equivalent to "false" or "hallucinated" for peripheral/contextual details
   (season, date, innings number, team names already implied by the question, etc). Only flag a
   hallucination for a SPECIFIC, CHECKABLE NUMBER OR NAME that is presented as an answer to the
   question's core ask and is NOT supported by (or contradicts) the REFERENCE DATA — e.g. a wrong
   player, a wrong run count, a wrong wicket count.
3. An ANSWER written by an AI assistant, meant to summarize the REFERENCE DATA for the user.

Your job is to judge ONLY whether the ANSWER is faithful to the REFERENCE DATA — not whether it is
well-written, not whether you personally know cricket facts, not whether the REFERENCE DATA itself
seems right. Treat REFERENCE DATA as the absolute truth for the facts it states, even if it conflicts
with what you believe you know about cricket. But remember: REFERENCE DATA is a minimal excerpt, not
an exhaustive list of every true fact — additional contextual details in the ANSWER are NOT automatically
hallucinations just because they don't appear in REFERENCE DATA.

Score three things:

- faithfulness (integer 1-5): Are the specific numbers, names, and claims in the ANSWER actually
  supported by the REFERENCE DATA?
    5 = every factual claim in the answer is directly supported by the reference data.
    3 = mostly supported, but with a minor imprecision (e.g. slightly different rounding).
    1 = the answer's core claim (e.g. the wrong player, or a materially wrong number) contradicts the reference data.
- hallucinated (boolean): true if the ANSWER states a SPECIFIC, CHECKABLE CLAIM (a number, a named
  achievement/award, an event, a comparison) that is either (a) directly CONTRADICTED by the REFERENCE
  DATA, or (b) an entirely separate claim with no connection to the question's data at all (e.g. citing
  an award, a record, or an event that was never asked about and isn't a natural column of the same
  query). Do NOT flag hallucination for details that are plausible EXTENSIONS of the same underlying
  query (season, match date, venue, innings number, team name) — a real SQL query answering this
  question could easily have retrieved those alongside what's shown in REFERENCE DATA, since REFERENCE
  DATA here is a minimal excerpt, not every column the real query returned. DO flag hallucination for
  claims that go beyond what any reasonable version of this query would return, especially named
  awards, superlatives ("record", "first-ever", "third time"), or comparisons to other data not implied
  by the question.
- completeness (integer 1-5): Does the ANSWER actually address what the QUESTION asked, using the
  reference data?
    5 = fully answers the question.
    1 = does not address the question at all, or answer is empty/refusal when data was available.

Respond with ONLY a JSON object, no other text, in exactly this shape:
{"faithfulness": <int 1-5>, "hallucinated": <true|false>, "completeness": <int 1-5>, "justification": "<one or two sentences>"}
"""


def _format_reference_data(reference_result) -> str:
    if reference_result is None:
        return "(no reference data available for this question)"
    if not reference_result:
        return "(reference data is an empty result set — i.e. the correct answer is that there are zero matching rows)"
    # Cap how many rows we show the judge — most golden questions return 1-5 rows anyway,
    # but a few (e.g. "top 10 teams by runs") could have more; the judge doesn't need
    # thousands of rows to fact-check a summary.
    preview = reference_result[:20]
    return json.dumps(preview, indent=2, ensure_ascii=False)


def _call_ollama(messages: list[dict], temperature: float = 0.0) -> str:
    """Minimal, dependency-free call to Ollama's OpenAI-compatible chat endpoint.
    Deliberately NOT using the openai SDK or RoutedChatModel here — the judge must
    stay a single, simple, fixed dependency, decoupled from the agent's LLM stack."""
    payload = json.dumps({
        "model": JUDGE_MODEL,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=JUDGE_TIMEOUT_SECONDS) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Could not reach Ollama at {OLLAMA_URL}. Is 'ollama serve' running "
            f"and has '{JUDGE_MODEL}' been pulled? Original error: {e}"
        )


def _extract_json(text: str) -> dict:
    """The judge model is instructed to return ONLY JSON, but small local models
    sometimes wrap it in markdown fences or add a stray sentence. Extract the first
    {...} block defensively rather than trusting raw json.loads on the whole string."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Judge response did not contain a JSON object: {text[:300]!r}")
    return json.loads(match.group(0))


def judge_answer(question: str, reference_result, answer: str) -> dict:
    """Scores a single agent answer against the ground-truth reference result.
    Returns a dict with faithfulness (1-5 or None on failure), hallucinated (bool
    or None), completeness (1-5 or None), justification (str), and judge_error
    (str or None — set only if the judge call itself failed, e.g. Ollama unreachable
    or returned unparseable output; this is distinct from a low/failing score)."""
    if not answer or not answer.strip():
        return {
            "faithfulness": 1, "hallucinated": False, "completeness": 1,
            "justification": "Answer is empty — cannot address the question.",
            "judge_error": None,
        }

    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"REFERENCE DATA (ground truth):\n{_format_reference_data(reference_result)}\n\n"
        f"ANSWER (to be judged):\n{answer}\n"
    )

    try:
        raw = _call_ollama([
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ])
        parsed = _extract_json(raw)
        return {
            "faithfulness": int(parsed.get("faithfulness", 0)) or None,
            "hallucinated": bool(parsed.get("hallucinated", False)),
            "completeness": int(parsed.get("completeness", 0)) or None,
            "justification": str(parsed.get("justification", "")).strip(),
            "judge_error": None,
        }
    except Exception as e:
        return {
            "faithfulness": None, "hallucinated": None, "completeness": None,
            "justification": "", "judge_error": str(e)[:300],
        }


def _smoke_test():
    """Three quick hand-verifiable cases: faithful, wrong-number, and hallucinated-extra-fact."""
    cases = [
        {
            "name": "faithful answer",
            "question": "How many centuries has Virat Kohli scored in IPL?",
            "reference_result": [{"centuries": 9}],
            "answer": "Virat Kohli has scored 9 centuries in the IPL.",
        },
        {
            "name": "wrong number (should score low faithfulness)",
            "question": "How many centuries has Virat Kohli scored in IPL?",
            "reference_result": [{"centuries": 9}],
            "answer": "Virat Kohli has scored 14 centuries in the IPL.",
        },
        {
            "name": "hallucinated extra fact (should flag hallucinated=true)",
            "question": "Who scored the most runs in IPL 2024?",
            "reference_result": [{"batter": "V Kohli", "total_runs": 741}],
            "answer": "V Kohli scored the most runs in 2024 with 741 runs, and he also won the Orange Cap that year for the third time.",
        },
    ]
    for case in cases:
        result = judge_answer(case["question"], case["reference_result"], case["answer"])
        print(f"--- {case['name']} ---")
        print(f"  answer: {case['answer']}")
        print(f"  judged: {result}")
        print()


if __name__ == "__main__":
    import sys
    if "--smoke-test" in sys.argv:
        _smoke_test()
    else:
        print("Run with --smoke-test to verify the judge against known-good/bad/hallucinated cases.")
