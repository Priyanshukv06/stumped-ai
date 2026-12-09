"""Stumped AI Streamlit interface."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from langchain_core.messages import HumanMessage

from ipl_agent.agent import run_agent
from ipl_agent.charts import CHART_TYPES, build_chart, chart_columns, infer_chart_spec


st.set_page_config(page_title="Stumped AI | IPL Analytics", page_icon="🏏", layout="wide")

st.markdown("""
<style>
  :root { color-scheme: dark; }
  .stApp { background: radial-gradient(circle at 85% 0%, #18304a 0, #0b1423 38%, #09111e 100%); }
  .block-container { max-width: 1160px; padding-top: 2rem; padding-bottom: 5rem; }
  [data-testid="stSidebar"] { background: #0e1b2d; border-right: 1px solid #253d53; }
  [data-testid="stChatMessage"] { background: #101f32; border: 1px solid #233a50; border-radius: 16px; margin-bottom: 14px; }
  [data-testid="stChatInput"] { border-radius: 14px; }
  .hero { padding: 1.5rem 1.7rem; margin-bottom: 1.25rem; border: 1px solid #31536a;
          border-radius: 20px; background: linear-gradient(115deg, #133044, #102336 55%, #182846); }
  .eyebrow { color: #75decb; text-transform: uppercase; letter-spacing: .16em; font-size: .78rem; font-weight: 700; }
  .hero h1 { color: #f2f7fb; font-size: 2.3rem; line-height: 1.1; margin: .45rem 0 .55rem; }
  .hero p { color: #c5d5e4; margin: 0; font-size: 1rem; }
  .feature { color: #bdd2df; font-size: .88rem; margin: .4rem 0 1.3rem; }
</style>
""", unsafe_allow_html=True)

EXAMPLES = [
    "Who scored the most runs in IPL 2024?",
    "Compare total IPL runs of Virat Kohli and Rohit Sharma.",
    "Plot Virat Kohli's runs in each IPL season.",
    "Show a chart of total runs scored by each team in IPL 2025.",
]
MAX_QUERIES_PER_SESSION = 15
MIN_QUERY_INTERVAL_SECONDS = 5


def cleanup_old_files(days: int = 2, max_files: int = 200) -> None:
    """Keep generated chart and CSV files bounded on a shared deployment."""
    cutoff = time.time() - days * 86400
    root = Path(__file__).resolve().parent
    for folder in ("query_results", "plots"):
        directory = root / folder
        if not directory.exists():
            continue
        files = [file for file in directory.iterdir() if file.is_file()]
        for file in files:
            if file.stat().st_mtime < cutoff:
                try:
                    file.unlink()
                except OSError:
                    pass
        remaining = sorted((file for file in directory.iterdir() if file.is_file()),
                           key=lambda file: file.stat().st_mtime)
        for file in remaining[:-max_files]:
            try:
                file.unlink()
            except OSError:
                pass


@st.cache_data(ttl=3600, show_spinner=False)
def load_result_table(path: str, modified: float) -> pd.DataFrame:
    return pd.read_csv(path)


def result_frame(path: str | None) -> pd.DataFrame | None:
    if not path or not os.path.isfile(path):
        return None
    try:
        return load_result_table(path, os.path.getmtime(path))
    except (OSError, ValueError, pd.errors.ParserError):
        return None


def render_chart(message: dict, frame: pd.DataFrame, message_index: int) -> None:
    if frame.empty:
        return
    try:
        default = message.get("chart_spec") or infer_chart_spec(frame, message.get("question", "IPL data"))
    except ValueError:
        return

    categories, measures = chart_columns(frame)
    if not measures:
        return
    one_row_comparison = len(frame) == 1 and len(measures) > 1
    with st.expander("Customize chart", expanded=False):
        left, middle, right = st.columns(3)
        kind_options = ["bar", "donut"] if one_row_comparison else list(CHART_TYPES)
        kind_default = default.get("type", "bar")
        kind = left.selectbox("Chart type", kind_options,
                              index=kind_options.index(kind_default) if kind_default in kind_options else 0,
                              key=f"chart_type_{message_index}")
        x_options = ["Auto"] if one_row_comparison else ["Auto"] + list(frame.columns)
        x_default = default.get("x")
        x_axis = middle.selectbox("Category / X axis", x_options,
                                  index=x_options.index(x_default) if x_default in x_options else 0,
                                  key=f"chart_x_{message_index}")
        if one_row_comparison:
            right.caption("All numeric measures are shown as separate items.")
            y_axis = default.get("y")
        else:
            y_axis = right.selectbox("Measure / Y axis", measures,
                                     index=measures.index(default.get("y")) if default.get("y") in measures else 0,
                                     key=f"chart_y_{message_index}")
        left, right = st.columns(2)
        max_items = len(measures) if len(frame) == 1 and len(measures) > 1 else len(frame)
        top_n = left.slider("Maximum bars / points", 1, min(max_items, 50),
                            min(default.get("top_n", 10), min(max_items, 50)),
                            key=f"chart_top_{message_index}")
        color_options = ["None"] if one_row_comparison else ["None"] + [c for c in categories if c != x_axis]
        color_default = default.get("color")
        color = right.selectbox("Group / color", color_options,
                                index=color_options.index(color_default) if color_default in color_options else 0,
                                key=f"chart_color_{message_index}")
    try:
        figure, used = build_chart(frame, message.get("question", "IPL data"),
                                   kind=kind, x=None if x_axis == "Auto" else x_axis,
                                   y=y_axis, color="" if color == "None" else color,
                                   top_n=top_n)
        st.plotly_chart(figure, width="stretch",
                        config={"displayModeBar": True, "toImageButtonOptions": {"format": "png", "scale": 2}})
        st.caption(f"{used['type'].title()} chart · {min(top_n, max_items)} displayed items · Based on the SQL result below")
        st.download_button("Download chart HTML", figure.to_html(include_plotlyjs=True),
                           file_name=f"stumped-chart-{message_index}.html", mime="text/html",
                           key=f"chart_download_{message_index}")
    except (ValueError, KeyError, TypeError) as exc:
        st.info(f"This chart combination is not available for these columns: {exc}")


def render_assistant(message: dict, message_index: int) -> None:
    st.markdown(message.get("content") or "I couldn't produce an answer for that question.")
    if message.get("route") == "error":
        st.error("The analysis failed. Try a shorter question or retry in a moment.")
    frame = result_frame(message.get("csv_path"))
    if message.get("plot_path") and frame is not None:
        render_chart(message, frame, message_index)
    elif message.get("plot_error"):
        st.info("The answer and data are available, but a chart could not be built for this result.")

    if frame is not None or message.get("sql_queries"):
        with st.expander("Explore the evidence", expanded=False):
            if frame is not None:
                st.markdown("**BigQuery result**")
                st.dataframe(frame, width="stretch", hide_index=True)
                st.download_button("Download CSV", frame.to_csv(index=False),
                                   file_name=f"stumped-result-{message_index}.csv", mime="text/csv",
                                   key=f"csv_download_{message_index}")
            for number, sql in enumerate(message.get("sql_queries", []), 1):
                st.markdown(f"**SQL query {number}**")
                st.code(sql, language="sql")
    if message.get("elapsed_seconds"):
        st.caption(f"{message.get('route', 'data').title()} · {message['elapsed_seconds']:.1f}s")


cleanup_old_files()
for key, initial in {"messages": [], "agent_history": [], "query_count": 0,
                     "last_query_time": 0.0, "pending_prompt": None}.items():
    if key not in st.session_state:
        st.session_state[key] = initial

with st.sidebar:
    st.markdown("### 🏏 Stumped AI")
    st.caption("Explore IPL records with live BigQuery data.")
    if st.button("New conversation", width="stretch"):
        st.session_state.messages = []
        st.session_state.agent_history = []
        st.session_state.pending_prompt = None
        st.rerun()
    st.divider()
    st.markdown("**Try a question**")
    for index, example in enumerate(EXAMPLES):
        if st.button(example, key=f"example_{index}", width="stretch"):
            st.session_state.pending_prompt = example
            st.rerun()
    st.divider()
    st.markdown("**How answers are made**")
    st.caption("IPL statistics are computed from BigQuery. Charts come directly from the returned rows, and you can change their type, axes, grouping, and size. Cricket trivia uses web search.")
    st.caption(f"Session: {st.session_state.query_count}/{MAX_QUERIES_PER_SESSION} questions")

st.markdown("""<div class="hero"><div class="eyebrow">IPL analytics, backed by data</div>
<h1>Ask better cricket questions.</h1>
<p>Get an answer, inspect its SQL and data, then explore the result as an interactive chart.</p></div>""",
unsafe_allow_html=True)
st.markdown('<div class="feature">⚡ Live statistics &nbsp;&nbsp; 📊 Explore charts &nbsp;&nbsp; 🔎 Inspect the SQL</div>',
            unsafe_allow_html=True)

if not st.session_state.messages:
    st.info("Start with a question below, or choose an example from the sidebar.")

for index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_assistant(message, index)
        else:
            st.markdown(message["content"])

typed_prompt = st.chat_input(
    "Ask about IPL records, compare players, or request a chart…",
    disabled=st.session_state.query_count >= MAX_QUERIES_PER_SESSION,
)
prompt = st.session_state.pending_prompt or typed_prompt
st.session_state.pending_prompt = None

if prompt:
    now = time.time()
    if st.session_state.query_count >= MAX_QUERIES_PER_SESSION:
        st.warning("This session has reached its question limit. Start a new browser session to continue.")
    elif now - st.session_state.last_query_time < MIN_QUERY_INTERVAL_SECONDS:
        wait = max(1, int(MIN_QUERY_INTERVAL_SECONDS - (now - st.session_state.last_query_time)) + 1)
        st.warning(f"Please wait about {wait} seconds before the next question. Your question was not used; you can send it again.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.status("Analyzing your question…", expanded=True) as status:
                st.write("Choosing the right source and running the query")
                start = time.time()
                result = run_agent(prompt, st.session_state.agent_history)
                elapsed = time.time() - start
                status.update(label="Analysis complete", state="complete", expanded=False)
            st.session_state.query_count += 1
            st.session_state.last_query_time = time.time()
            if result.get("route") in {"data", "trivia"} and result.get("messages_update"):
                st.session_state.agent_history.extend([HumanMessage(content=prompt), result["messages_update"]])
                st.session_state.agent_history = st.session_state.agent_history[-10:]
            message = {"role": "assistant", "content": result.get("answer", ""),
                       "question": prompt, "route": result.get("route", ""),
                       "plot_path": result.get("plot_path", ""),
                       "chart_spec": result.get("chart_spec", {}),
                       "plot_error": result.get("plot_error", ""),
                       "csv_path": result.get("csv_path", ""),
                       "sql_queries": result.get("sql_queries", []),
                       "elapsed_seconds": elapsed}
            st.session_state.messages.append(message)
            render_assistant(message, len(st.session_state.messages) - 1)
