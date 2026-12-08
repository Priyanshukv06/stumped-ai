"""Regression checks for failures found during the golden-set run."""

from types import SimpleNamespace
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.messages import AIMessage, HumanMessage

from ipl_agent.agent import _ensure_query_limit, check_plot_needed
from ipl_agent.llm.langchain_wrapper import (
    _langchain_to_openai,
    _openai_msg_to_langchain,
)
from ipl_agent.llm.models import ModelInfo
from ipl_agent.llm.router import RoutedLLMBackend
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


def test_default_limit_is_inserted_before_trailing_semicolon():
    assert _ensure_query_limit("SELECT 1;") == "SELECT 1 LIMIT 1000"
    assert _ensure_query_limit("SELECT 1 LIMIT 5;") == "SELECT 1 LIMIT 5"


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


if __name__ == "__main__":
    test_gemini_thought_signature_survives_tool_call_round_trip()
    test_result_comparison_accepts_extra_columns_but_rejects_wrong_value()
    test_default_limit_is_inserted_before_trailing_semicolon()
    test_plot_routing_skips_single_value_unless_requested()
    test_model_server_error_tries_next_model_on_same_provider()
    print("5 regression checks passed")
