"""Live latency / per-type charts and margin-of-error cards."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui.evaluator.constants import PER_QUESTION_RANKING
from ui.evaluator.theme import colorway, latency_colors, style_fig
from ui.common import (
    END_TO_END_METRICS,
    GENERATION_METRICS,
    RETRIEVAL_METRICS,
    available_metrics,
    margin_of_error,
)


# ---------------------------------------------------------------------------
# Latency / type charts (shared with metric_visualizer patterns)
# ---------------------------------------------------------------------------
def _group_latency_cols(df: pd.DataFrame, metric_keys: Sequence[str]) -> List[str]:
    cols = []
    for m in metric_keys:
        lat = f"{m}_latency_ms"
        if lat in df.columns and df[lat].notna().any():
            cols.append(lat)
    return cols


def _row_group_mean_latency(row: pd.Series, latency_cols: Sequence[str]) -> float:
    if not latency_cols:
        return float("nan")
    vals = [float(row[c]) for c in latency_cols if pd.notna(row.get(c))]
    return float(np.mean(vals)) if vals else float("nan")


def build_latency_series(df: pd.DataFrame) -> pd.DataFrame:
    ret_lat = _group_latency_cols(df, list(RETRIEVAL_METRICS) + list(PER_QUESTION_RANKING))
    gen_lat = _group_latency_cols(df, list(GENERATION_METRICS))
    e2e_lat = _group_latency_cols(df, list(END_TO_END_METRICS))
    records = []
    for i, (_, row) in enumerate(df.iterrows()):
        records.append(
            {
                "row": i + 1,
                "agent_ms": float(row["agent_latency_ms"])
                if "agent_latency_ms" in row and pd.notna(row["agent_latency_ms"])
                else np.nan,
                "retrieval_ms": _row_group_mean_latency(row, ret_lat),
                "generation_ms": _row_group_mean_latency(row, gen_lat),
                "end_to_end_ms": _row_group_mean_latency(row, e2e_lat),
            }
        )
    return pd.DataFrame(records)


def render_latency_charts(df: pd.DataFrame, key_prefix: str = "live") -> None:
    lat_df = build_latency_series(df)
    if lat_df.empty:
        return
    st.subheader("Latency over questions")
    fig = go.Figure()
    c_agent, c_ret, c_gen, c_e2e = latency_colors()
    for col, name, color in [
        ("agent_ms", "Agent call", c_agent),
        ("retrieval_ms", "Retrieval metrics (mean)", c_ret),
        ("generation_ms", "Generation metrics (mean)", c_gen),
        ("end_to_end_ms", "End-to-end metrics (mean)", c_e2e),
    ]:
        if lat_df[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=lat_df["row"],
                    y=lat_df[col],
                    mode="lines+markers",
                    name=name,
                    line=dict(color=color, width=2),
                    marker=dict(size=5),
                )
            )
    fig.update_layout(
        xaxis_title="Question # (processed order)",
        yaxis_title="Latency (ms)",
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=40, b=40),
    )
    style_fig(fig)
    st.plotly_chart(fig, width="stretch", theme=None, key=f"{key_prefix}_lat_line")


def build_type_means(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    if "type" not in df.columns or df["type"].isna().all():
        return None
    ret_m = available_metrics(df, {**RETRIEVAL_METRICS, **{k: k for k in PER_QUESTION_RANKING}})
    gen_m = available_metrics(df, GENERATION_METRICS)
    e2e_m = available_metrics(df, END_TO_END_METRICS)

    def _mean_group(grp: pd.DataFrame, metrics: List[str]) -> float:
        vals = [float(grp[m].mean()) for m in metrics if grp[m].notna().any()]
        return float(np.mean(vals)) if vals else float("nan")

    rows = []
    for qtype, grp in df.groupby("type", dropna=True):
        rows.append(
            {
                "type": str(qtype),
                "retrieval": _mean_group(grp, ret_m),
                "generation": _mean_group(grp, gen_m),
                "end_to_end": _mean_group(grp, e2e_m),
                "n": len(grp),
            }
        )
    return pd.DataFrame(rows) if rows else None


def render_type_metric_chart(df: pd.DataFrame, key_prefix: str = "live") -> None:
    type_df = build_type_means(df)
    if type_df is None or type_df.empty:
        return
    st.subheader("Mean scores by question type")
    long = type_df.melt(
        id_vars=["type", "n"],
        value_vars=["retrieval", "generation", "end_to_end"],
        var_name="group",
        value_name="mean_score",
    )
    fig = px.scatter(
        long,
        x="n",
        y="mean_score",
        color="type",
        symbol="group",
        title="Mean metric scores by failure-mode type",
        labels={
            "mean_score": "Mean score",
            "n": "Number of questions (n)",
            "type": "Question type",
            "group": "Group",
        },
        range_y=[0, 1.05],
        color_discrete_sequence=colorway(),
    )
    fig.update_traces(marker=dict(size=12))
    fig.update_layout(height=380)
    style_fig(fig)
    st.plotly_chart(fig, width="stretch", theme=None, key=f"{key_prefix}_type_means")


def render_moe_cards(n: int, confidence: float, target_moe: float) -> None:
    moe = margin_of_error(n, confidence)
    st.subheader("Margin of Error (worst-case σ = 0.5)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Processed rows (n)", n)
    c2.metric("Confidence level", f"{confidence * 100:.0f}%")
    c3.metric("Current MoE (±)", f"{moe:.4f}" if not np.isnan(moe) else "—")
    c4.metric("Target MoE", f"{target_moe:.4f}")
