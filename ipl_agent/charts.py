"""Deterministic, inspectable Plotly charts for BigQuery result tables.

The agent supplies data and a question. This module chooses a useful default
chart and renders it without executing model-generated Python.
"""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


PALETTE = ["#68D8C4", "#F7B267", "#8EA9FF", "#F484A7", "#C9A7F5", "#E8D36A"]
IDENTIFIERS = {"match_id", "key", "inning", "id"}
CHART_TYPES = ("bar", "line", "donut", "scatter", "grouped", "stacked", "heatmap")


def chart_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return useful category and measure columns, excluding internal IDs."""
    columns = [str(column) for column in frame.columns]
    numeric = [column for column in columns if pd.api.types.is_numeric_dtype(frame[column])
               and column.lower() not in IDENTIFIERS]
    category = [column for column in columns if column not in numeric
                and column.lower() not in IDENTIFIERS]
    # Over number is a legitimate x-axis in time/over plots, despite being numeric.
    if "over" in columns and "over" not in category:
        category.insert(0, "over")
    return category, numeric


def _pick_measure(measures: list[str], question: str) -> str:
    q = question.lower()
    for phrase in ("economy", "strike rate", "wickets", "runs", "wins",
                   "sixes", "fours", "maidens", "balls", "score"):
        if phrase in q:
            token = phrase.replace(" ", "_").rstrip("s")
            match = next((column for column in measures if token in column.lower()), None)
            if match:
                return match
    return next((column for column in measures if column.lower() not in {"total_balls", "balls"}), measures[0])


def infer_chart_spec(frame: pd.DataFrame, question: str) -> dict:
    """Choose an honest default from the question and the result shape."""
    if frame.empty:
        raise ValueError("There are no rows to chart.")
    categories, measures = chart_columns(frame)
    if not measures:
        raise ValueError("The result has no numeric measure to chart.")
    q = question.lower()
    x = next((c for c in categories if c.lower() in {"season", "date", "year", "over"}), None)
    x = x or (categories[0] if categories else None)
    color = next((c for c in categories if c != x and frame[c].nunique(dropna=True) <= 6), None)
    y = _pick_measure(measures, question)
    ascending = bool(re.search(r"\b(lowest|least|fewest|minimum|smallest)\b", q)
                     or ("best" in q and "economy" in q))

    if len(frame) == 1 and len(measures) > 1:
        kind = "bar"
        x = None  # one row with several metrics becomes metric/value bars
        color = None
    elif re.search(r"\b(scatter|correlation|relationship)\b", q) and len(measures) > 1:
        kind = "scatter"
    elif re.search(r"\b(heatmap|matrix)\b", q) and color:
        kind = "heatmap"
    elif re.search(r"\b(share|percentage|proportion|distribution|pie|donut)\b", q) and len(frame) <= 8:
        kind = "donut"
    elif x and (x.lower() in {"season", "date", "year", "over"}
                or re.search(r"\b(trend|over time|season by season|year by year|line)\b", q)):
        kind = "line"
    elif color and re.search(r"\b(compare|versus|vs\.?|by team|by season)\b", q):
        kind = "grouped"
    else:
        kind = "bar"

    item_count = len(measures) if len(frame) == 1 and len(measures) > 1 else len(frame)
    requested_count = re.search(r"\b(?:top|bottom|first|last)\s+(\d{1,2})\b", q)
    default_count = int(requested_count.group(1)) if requested_count else 10
    return {"type": kind, "x": x, "y": y, "color": color,
            "top_n": min(max(1, default_count), item_count, 50), "ascending": ascending,
            "title": question.strip().rstrip("?.")[:100]}


def build_chart(frame: pd.DataFrame, question: str, *, kind: str | None = None,
                x: str | None = None, y: str | None = None, color: str | None = None,
                top_n: int | None = None) -> tuple[go.Figure, dict]:
    """Build a chart from data only; invalid UI overrides fall back to defaults."""
    spec = infer_chart_spec(frame, question)
    categories, measures = chart_columns(frame)
    if kind in CHART_TYPES:
        spec["type"] = kind
    if x in frame.columns:
        spec["x"] = x
    if y in measures:
        spec["y"] = y
    if color == "":
        spec["color"] = None
    elif color in frame.columns and color != spec["x"]:
        spec["color"] = color
    if top_n is not None:
        item_count = len(measures) if len(frame) == 1 and len(measures) > 1 else len(frame)
        spec["top_n"] = max(1, min(int(top_n), min(item_count, 50)))

    kind = spec["type"]
    x, y, color = spec["x"], spec["y"], spec["color"]
    title = spec["title"]
    data = frame.copy()

    if x is None and len(data) > 1:
        # Preserve every row in numeric-only results instead of treating the
        # first row as a one-row metric comparison.
        data.insert(0, "result_row", [f"Row {i}" for i in range(1, len(data) + 1)])
        x = "result_row"
        spec["x"] = x

    if x is None:
        # A one-row result with several measures (e.g. batting first vs
        # second wins) is more useful as a metric comparison than one dot.
        metric_cols = [c for c in measures if pd.notna(data.iloc[0][c])]
        if not metric_cols:
            raise ValueError("The result has no plottable values.")
        data = pd.DataFrame({"metric": metric_cols,
                             "value": [data.iloc[0][c] for c in metric_cols]})
        x, y, color = "metric", "value", None
        if kind not in {"bar", "donut"}:
            kind = "bar"
            spec["type"] = kind
        spec.update({"x": x, "y": y, "color": None})

    if kind in {"bar", "donut", "grouped", "stacked"}:
        if kind == "donut" and data[x].nunique(dropna=True) > 12:
            kind = "bar"
            spec["type"] = kind
        if kind in {"grouped", "stacked"} and not color:
            kind = "bar"
            spec["type"] = kind
        if kind in {"grouped", "stacked"}:
            ranked = (data.groupby(x, dropna=False)[y].sum()
                      .sort_values(ascending=spec["ascending"]).head(spec["top_n"]))
            data = data[data[x].isin(ranked.index)]
        else:
            data = data.sort_values(y, ascending=spec["ascending"]).head(spec["top_n"])

    if kind == "donut":
        fig = px.pie(data, names=x, values=y, hole=0.55, color_discrete_sequence=PALETTE)
        fig.update_traces(textposition="inside", textinfo="percent+label")
    elif kind in {"grouped", "stacked"}:
        fig = px.bar(data, x=x, y=y, color=color,
                     barmode="group" if kind == "grouped" else "stack",
                     color_discrete_sequence=PALETTE)
    elif kind == "line":
        data = data.sort_values(x)
        if data[x].nunique(dropna=False) > spec["top_n"]:
            selected = data[x].drop_duplicates().tail(spec["top_n"])
            data = data[data[x].isin(selected)]
        fig = px.line(data, x=x, y=y, color=color, markers=True,
                      color_discrete_sequence=PALETTE)
    elif kind == "scatter":
        if len(data) > spec["top_n"]:
            data = data.sort_values(y, ascending=False).head(spec["top_n"])
        numeric_x = x if x in measures else next((m for m in measures if m != y), None)
        if numeric_x is None:
            raise ValueError("A scatter plot needs two numeric measures.")
        fig = px.scatter(data, x=numeric_x, y=y, color=color,
                         hover_name=x if x in categories else None,
                         color_discrete_sequence=PALETTE)
        spec["x"] = numeric_x
    elif kind == "heatmap":
        if not color:
            raise ValueError("A heatmap needs two category columns.")
        ranked = (data.groupby(x, dropna=False)[y].sum()
                  .sort_values(ascending=False).head(spec["top_n"]))
        data = data[data[x].isin(ranked.index)]
        matrix = data.pivot_table(index=color, columns=x, values=y, aggfunc="sum", fill_value=0)
        fig = px.imshow(matrix, color_continuous_scale=[[0, "#17233A"], [1, "#68D8C4"]],
                        aspect="auto", text_auto=True)
    else:
        # Horizontal bars keep long player/team labels readable. Highest value
        # is placed at the top, and the top-N control prevents overcrowding.
        data = data.sort_values(y, ascending=spec["ascending"]).head(spec["top_n"])
        fig = px.bar(data, x=y, y=x, color=color, orientation="h",
                     color_discrete_sequence=PALETTE)
        fig.update_yaxes(categoryorder="total descending" if spec["ascending"] else "total ascending")

    fig.update_layout(title={"text": title, "x": 0.02}, template="plotly_dark",
                      paper_bgcolor="#0D1525", plot_bgcolor="#111D30",
                      font={"color": "#E6EEF8", "family": "Arial"},
                      margin={"l": 16, "r": 16, "t": 76, "b": 24},
                      height=440, legend_title_text="")
    return fig, spec


def save_chart(csv_path: str, question: str, output_dir: str) -> tuple[str, dict]:
    frame = pd.read_csv(csv_path)
    fig, spec = build_chart(frame, question)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.abspath(os.path.join(output_dir, f"chart_{uuid.uuid4().hex}.html"))
    fig.write_html(path, include_plotlyjs="cdn", full_html=True)
    return path, spec
