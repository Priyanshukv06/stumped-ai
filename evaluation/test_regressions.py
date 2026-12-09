"""Regression checks for failures found during the golden-set run."""

from types import SimpleNamespace
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.messages import AIMessage, HumanMessage
import pandas as pd

from ipl_agent.agent import _ensure_query_limit, _sql_scope_issue, check_plot_needed, plot_node
from ipl_agent.charts import build_chart, infer_chart_spec
from ipl_agent.guardrails import validate_sql
from ipl_agent.llm.langchain_wrapper import (
    _langchain_to_openai,
    _openai_msg_to_langchain,
)
from ipl_agent.llm.models import ModelInfo
from ipl_agent.llm.router import RoutedLLMBackend, _gemini_history
from evaluation.score_eval import result_sets_match


def test_gemini_thought_signature_survives_tool_call_round_trip():
    signature = "opaque-provider-signature"
    tool_call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="execute_bq_query", arguments='{"sql_query":"SELECT 1"}'),
        model_extra={"extra_content": {"google": {"thought_signature": signature}}},
    )
    response = SimpleNamespace(content=None, tool_calls=[tool_call])

    converted = _openai_msg_to_langchain(response)
    assert isinstance(converted, AIMessage)
    outgoing = _langchain_to_openai([converted])[0]
    assert outgoing["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == signature


def test_result_comparison_accepts_extra_columns_but_rejects_wrong_value():
    reference = [{"batter": "V Kohli", "total_runs": 741}]
    actual = [{"player": "V Kohli", "runs": 741.0, "season": "2024"}]
    assert result_sets_match(reference, actual)[0]
    actual[0]["runs"] = 740
    assert not result_sets_match(reference, actual)[0]
    wide = [{"won_batting_first": 35, "won_batting_second": 36}]
    long = [{"win_by_batting": "Batting First", "matches_won": 35},
            {"win_by_batting": "Batting Second", "matches_won": 36}]
    assert result_sets_match(wide, long)[0]
    long[1]["matches_won"] = 35
    assert not result_sets_match(wide, long)[0]
    completed = [{"team": "RCB", "runs": 49, "wickets": 10}]
    projected = [{"team": "RCB", "runs": 49}]
    assert result_sets_match(completed, projected, sql="SELECT team, runs FROM totals WHERE wickets = 10")[0]
    assert not result_sets_match(completed, projected, sql="SELECT team, runs FROM totals")[0]


def test_default_limit_is_inserted_before_trailing_semicolon():
    assert _ensure_query_limit("SELECT 1;") == "SELECT 1 LIMIT 1000"
    assert _ensure_query_limit("SELECT 1 LIMIT 5;") == "SELECT 1 LIMIT 5"
    assert _ensure_query_limit("SELECT 1 LIMIT 100000;") == "SELECT 1 LIMIT 1000"
    assert _ensure_query_limit("SELECT * FROM (SELECT 1 LIMIT 5)") == "SELECT * FROM (SELECT 1 LIMIT 5) LIMIT 1000"


def test_sql_guardrail_rejects_multiple_statements():
    assert validate_sql("SELECT 1") is None
    assert validate_sql("SELECT 1; SELECT 2")
    assert validate_sql("CALL some_procedure()")
    assert validate_sql("SELECT t.runs + t.total_extras FROM `p.d.totals` t")
    assert validate_sql("SELECT t.runs FROM `p.d.totals` t") is None


def test_sql_scope_check_catches_wrong_answer_shapes():
    assert _sql_scope_issue("Which batter has the best strike rate?", "SELECT batter FROM t ORDER BY rate DESC LIMIT 5")
    assert not _sql_scope_issue("Top 5 batters by strike rate", "SELECT batter FROM t ORDER BY rate DESC LIMIT 5")
    assert _sql_scope_issue("What is the best bowling figure?", "SELECT COUNT(*) FROM t")
    assert _sql_scope_issue("Most runs in their title-winning 2022 season", "SELECT SUM(runs) FROM t JOIN m ON 1=1 WHERE m.winner = 'GT'")


def test_plot_routing_skips_single_value_unless_requested():
    with TemporaryDirectory() as directory:
        csv_path = Path(directory) / "result.csv"
        csv_path.write_text("player,runs\nT Stubbs,252\n", encoding="utf-8")
        state = {"messages": [HumanMessage(content="Who scored the most runs?")], "query_data": str(csv_path)}
        assert check_plot_needed(state)["route"] == "end"
        state["messages"] = [HumanMessage(content="Plot who scored the most runs")]
        assert check_plot_needed(state)["route"] == "plot"
        csv_path.write_text("player,runs\nT Stubbs,252\nV Kohli,250\n", encoding="utf-8")
        state["messages"] = [HumanMessage(content="Compare the two players")]
        assert check_plot_needed(state)["route"] == "plot"
        csv_path.write_text("wins_batting_first,wins_batting_second\n35,39\n", encoding="utf-8")
        state["messages"] = [HumanMessage(content="How many wins batting first versus batting second?")]
        assert check_plot_needed(state)["route"] == "plot"


def test_model_server_error_tries_next_model_on_same_provider():
    backend = RoutedLLMBackend()
    backend._keys["gemini"] = ["test-key"]
    backend.chain = lambda: [
        ModelInfo("overloaded", "model-a", "gemini"),
        ModelInfo("available", "model-b", "gemini"),
    ]
    attempted = []

    async def fake_call(model, *_args):
        attempted.append(model.id)
        if model.id == "model-a":
            error = RuntimeError("temporary overload")
            error.status_code = 503
            raise error
        return SimpleNamespace(content="ok")

    backend._call_raw = fake_call
    result = asyncio.run(backend.route_chat([{"role": "user", "content": "hello"}]))
    assert result.content == "ok"
    assert attempted == ["model-a", "model-b"]


def test_gemini_accepts_unsigned_external_tool_history_without_mutation():
    original = [{"role": "assistant", "tool_calls": [{"id": "external", "type": "function",
                "function": {"name": "lookup", "arguments": "{}"}}]}]
    adapted = _gemini_history(original)
    assert adapted[0]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "skip_thought_signature_validator"
    assert "extra_content" not in original[0]["tool_calls"][0]
    signed = [{"role": "assistant", "tool_calls": [{"id": "gemini", "extra_content":
              {"google": {"thought_signature": "real-signature"}}}]}]
    assert _gemini_history(signed)[0]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "real-signature"


def test_chart_choice_and_top_n():
    ranking = pd.DataFrame({"team": ["A", "B", "C"], "runs": [100, 80, 60]})
    assert infer_chart_spec(ranking, "Top teams by runs")["type"] == "bar"
    assert infer_chart_spec(ranking, "Top 2 teams by runs")["top_n"] == 2
    fig, spec = build_chart(ranking, "Top teams by runs", top_n=2)
    assert spec["top_n"] == 2 and len(fig.data[0].x) == 2
    trend = pd.DataFrame({"season": ["2023", "2024"], "runs": [500, 650]})
    assert infer_chart_spec(trend, "Runs each season")["type"] == "line"
    comparison = pd.DataFrame({"won_batting_first": [35], "won_batting_second": [36]})
    fig, spec = build_chart(comparison, "Batting first versus second")
    assert spec["type"] == "bar" and len(fig.data[0].x) == 2
    share = pd.DataFrame({"team": ["A", "B"], "wins": [8, 6]})
    assert infer_chart_spec(share, "Share of wins by team")["type"] == "donut"
    economy = pd.DataFrame({"bowler": ["A", "B"], "total_balls": [400, 500], "economy": [6.5, 7.1]})
    economy_spec = infer_chart_spec(economy, "Top bowlers with best economy rate (minimum 300 balls)")
    assert economy_spec["y"] == "economy" and economy_spec["ascending"] is True
    grouped = pd.DataFrame({"team": ["A", "B"], "season": ["2023", "2024"], "runs": [10, 12]})
    _, no_group = build_chart(grouped, "Compare runs by season", color="")
    assert no_group["color"] is None
    series = pd.DataFrame({"team": ["A", "A", "B", "B"],
                           "season": ["2023", "2024", "2023", "2024"],
                           "runs": [10, 12, 8, 7]})
    series_figure, _ = build_chart(series, "Compare runs by team", kind="grouped",
                                   x="team", color="season", top_n=1)
    assert sum(len(trace.x) for trace in series_figure.data) == 2
    numeric_only = pd.DataFrame({"runs": [100, 90, 80], "wickets": [4, 3, 2]})
    figure, numeric_spec = build_chart(numeric_only, "Runs in each result")
    assert numeric_spec["x"] == "result_row" and len(figure.data[0].x) == 3


def test_failed_chart_does_not_reuse_previous_file():
    state = {"messages": [HumanMessage(content="Plot IPL runs")],
             "query_data": "missing-result.csv"}
    result = plot_node(state)
    assert result["plot_path"] == "" and result["plot_error"]


if __name__ == "__main__":
    test_gemini_thought_signature_survives_tool_call_round_trip()
    test_result_comparison_accepts_extra_columns_but_rejects_wrong_value()
    test_default_limit_is_inserted_before_trailing_semicolon()
    test_sql_guardrail_rejects_multiple_statements()
    test_sql_scope_check_catches_wrong_answer_shapes()
    test_plot_routing_skips_single_value_unless_requested()
    test_model_server_error_tries_next_model_on_same_provider()
    test_gemini_accepts_unsigned_external_tool_history_without_mutation()
    test_chart_choice_and_top_n()
    test_failed_chart_does_not_reuse_previous_file()
    print("10 regression checks passed")
