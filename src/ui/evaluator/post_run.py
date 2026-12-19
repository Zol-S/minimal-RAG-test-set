"""Post-run analysis tabs."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.evaluator.constants import PER_QUESTION_RANKING
from ui.evaluator.theme import palette, style_fig
from ui.common import (
    END_TO_END_METRICS,
    GENERATION_METRICS,
    RETRIEVAL_METRICS,
    agent_metric_columns,
    chunk_count,
    metric_latency_ms,
    numeric,
)


# ---------------------------------------------------------------------------
# Post-run tabs (lightweight reuse of metric_visualizer patterns)
# ---------------------------------------------------------------------------
def render_post_run_tabs(df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    tab_agent, tab_eval = st.tabs(["🤖 Agent metrics", "📏 Evaluation metrics"])

    with tab_agent:
        st.subheader("Agent telemetry")
        mapping = agent_metric_columns(df)
        if mapping:
            rows = []
            for label, col in mapping.items():
                s = numeric(df, col).dropna()
                if s.empty:
                    continue
                rows.append(
                    {
                        "metric": label,
                        "mean": float(s.mean()),
                        "median": float(s.median()),
                        "n": int(s.count()),
                    }
                )
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        if "type" in df.columns and "agent_latency_ms" in df.columns:
            by_type = (
                df.groupby("type")["agent_latency_ms"]
                .agg(["mean", "median", "count"])
                .reset_index()
            )
            st.caption("Latency by failure mode")
            st.dataframe(by_type, width="stretch", hide_index=True)
        if "agent_latency_ms" in df.columns and df["agent_latency_ms"].notna().any():
            fig = px.histogram(
                df, x="agent_latency_ms", nbins=30, title="Agent latency distribution",
                color_discrete_sequence=[palette()["accent_fill"]],
            )
            style_fig(fig)
            st.plotly_chart(fig, width="stretch", theme=None, key="post_agent_hist")

    with tab_eval:
        st.subheader("Score metrics")
        score_cols = [
            c
            for c in df.columns
            if c
            in list(RETRIEVAL_METRICS)
            + list(GENERATION_METRICS)
            + list(END_TO_END_METRICS)
            + list(PER_QUESTION_RANKING)
            and df[c].notna().any()
        ]
        if score_cols:
            rows = []
            for c in score_cols:
                s = numeric(df, c).dropna()
                rows.append(
                    {
                        "metric": c,
                        "mean": float(s.mean()),
                        "median": float(s.median()),
                        "n": int(s.count()),
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            if "type" in df.columns:
                by_type = df.groupby("type")[score_cols].mean(numeric_only=True).reset_index()
                st.caption("Mean scores by failure mode")
                st.dataframe(by_type, width="stretch", hide_index=True)

        lat_series = metric_latency_ms(df)
        if lat_series is not None and lat_series.notna().any():
            st.caption("Total metric latency (ms) distribution")
            fig = px.histogram(
                x=lat_series.dropna(), nbins=30, labels={"x": "metric latency ms"},
                color_discrete_sequence=[palette()["accent_fill"]],
            )
            style_fig(fig)
            st.plotly_chart(fig, width="stretch", theme=None, key="post_metric_lat")

        if "n_contexts" in df.columns or "generation_chunks" in df.columns:
            st.subheader("Retrieved-chunk statistics")
            if "n_contexts" in df.columns:
                st.metric("Mean n_contexts", f"{numeric(df, 'n_contexts').mean():.2f}")
            if "generation_chunks" in df.columns:
                lengths = df["generation_chunks"].apply(chunk_count)
                st.metric("Mean chunk_length (count)", f"{lengths.mean():.2f}")
