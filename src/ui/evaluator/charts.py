"""Live timing / failure-mode charts and margin-of-error cards."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.sampling_plan import TypePlan
from ui.evaluator.live_panels import METRIC_LABELS
from ui.evaluator.theme import latency_colors, palette, style_fig
from ui.common import margin_of_error


# ---------------------------------------------------------------------------
# Live charts: per-question timings and questions per failure mode
# ---------------------------------------------------------------------------
# (column in the timings frame, legend label)
TIMING_SERIES = [
    ("question_gen_s", "Question generation"),
    ("agent_s", "Agent response"),
    ("evaluation_s", "Evaluation"),
]


def render_latency_charts(timings: pd.DataFrame, key_prefix: str = "live") -> None:
    """Per-question elapsed time (seconds) of the three pipeline stages.

    ``timings`` has one row per processed question with a ``row`` column
    (1-based processing order) and the columns named in ``TIMING_SERIES``.
    Question generation and agent response use the left y-axis, evaluation the right.
    """
    if timings is None or timings.empty:
        return
    st.subheader("Latency over questions")
    fig = go.Figure()
    for (col, name), color in zip(TIMING_SERIES, latency_colors()):
        if col in timings.columns and timings[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=timings["row"],
                    y=timings[col],
                    mode="lines+markers",
                    name=name,
                    line=dict(color=color, width=2),
                    marker=dict(size=5),
                    yaxis="y2" if col == "evaluation_s" else "y",
                )
            )
    fig.update_layout(
        xaxis_title="Question # (processed order)",
        yaxis_title="Question generation / agent response (s)",
        yaxis2=dict(
            title=dict(text="Evaluation (s)", font=dict(color=palette()["muted"])),
            tickfont=dict(color=palette()["muted"]),
            overlaying="y",
            side="right",
            showgrid=False,
            tickmode="auto",
        ),
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=40, b=40),
    )
    style_fig(fig)
    st.plotly_chart(fig, width="stretch", theme=None, key=f"{key_prefix}_lat_line")


def render_failure_mode_counts(
    counts: Dict[str, int], modes: Sequence[str], key_prefix: str = "live"
) -> None:
    """Bar chart: number of questions generated per failure mode."""
    if not counts:
        return
    st.subheader("Questions generated per failure mode")
    fig = go.Figure(
        go.Bar(
            x=list(modes),
            y=[int(counts.get(m, 0)) for m in modes],
            marker=dict(color=palette()["accent_fill"]),
            text=[int(counts.get(m, 0)) for m in modes],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        xaxis_title="Failure mode",
        yaxis_title="Questions generated",
        height=420,
        margin=dict(t=30, b=40),
        bargap=0.35,
    )
    fig.update_xaxes(tickangle=-30, automargin=True)
    fig.update_yaxes(rangemode="tozero", dtick=1 if max(counts.values(), default=0) <= 10 else None)
    style_fig(fig)
    st.plotly_chart(fig, width="stretch", theme=None, key=f"{key_prefix}_mode_counts")


def render_moe_cards(n: int, confidence: float, target_moe: float) -> None:
    moe = margin_of_error(n, confidence)
    st.subheader("Margin of Error (worst-case σ = 0.5)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Processed rows (n)", n)
    c2.metric("Confidence level", f"{confidence * 100:.0f}%")
    c3.metric("Current MoE (±)", f"{moe:.4f}" if not np.isnan(moe) else "—")
    c4.metric("Target MoE", f"{target_moe:.4f}")


def render_type_progress(status: pd.DataFrame, confidence: float, target_moe: float) -> None:
    """Progress of every question type towards its own target (``PlanTracker.type_status``)."""
    st.subheader("Progress per question type")
    c1, c2, c3 = st.columns(3)
    c1.metric("Types finished", f"{int((status['status'] == 'Target met').sum())} / {len(status)}")
    c2.metric("Confidence level", f"{confidence * 100:.0f}%")
    c3.metric("Target MoE (±)", f"{target_moe:.3f}")
    st.dataframe(
        pd.DataFrame(
            {
                "Question type": status["type"],
                "Status": status["status"],
                "Progress": status["progress"],
                "Valid scores": status["valid"],
                "Needed": status["needed"],
                "Attempts": [f"{a} / {b}" for a, b in zip(status["attempts"], status["max_attempts"])],
                "Current MoE (±)": status["moe"],
                "Largest σ": [METRIC_LABELS.get(m, m) for m in status["governing_metric"]],
            }
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "Progress": st.column_config.ProgressColumn(
                format="percent", min_value=0, max_value=1, color=palette()["accent_fill"]
            ),
            "Valid scores": st.column_config.NumberColumn(
                help="Scores of the controlled metric with the fewest valid values."
            ),
            "Current MoE (±)": st.column_config.NumberColumn(format="%.3f"),
        },
    )


def render_plan_preview(plan: List[TypePlan]) -> None:
    """Questions needed per question type before the run starts."""
    st.dataframe(
        pd.DataFrame(
            {
                "Question type": [p.type for p in plan],
                "Questions needed": [p.n for p in plan],
                "Largest σ": [METRIC_LABELS.get(p.governing_metric, p.governing_metric) for p in plan],
                "σ used": [p.sigma[p.governing_metric] for p in plan],
                "σ from": [p.source[p.governing_metric] for p in plan],
                "Pilot for": [", ".join(METRIC_LABELS.get(m, m) for m in p.pilot_pending) or "—" for p in plan],
            }
        ),
        width="stretch",
        hide_index=True,
        column_config={"σ used": st.column_config.NumberColumn(format="%.3f")},
    )
