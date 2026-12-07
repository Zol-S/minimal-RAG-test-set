"""
Streamlit on-the-fly RAG Evaluation Dashboard

- Loads a questions CSV
- Calls the agent (configs/agent.yaml) for every row
- Evaluates metrics selected in the sidebar checkboxes
- Live tqdm-style progress bar (%, elapsed, remaining)
- Charts update as each row completes
- Shows confidence and margin of error per metric (bar chart)
- Latency line charts (agent / retrieval / generation / end-to-end) with optional log y-axis
- Mean scores by question type (score vs n, coloured by type)
- Configurable confidence-level margin of error (worst-case σ = 0.5)
- After a run (or when a complete output is loaded): Agent metrics, Evaluation
  metrics and Margin of Error tabs (observed-σ MoE, default 99% confidence)

Usage (from project root):
  streamlit run src/ui/metric_visualizer.py
  streamlit run src/ui/metric_visualizer.py -- --questions path/to/questions.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Path bootstrap
#   this file lives at:  <PROJECT_ROOT>/src/ui/metric_visualizer.py
# ---------------------------------------------------------------------------
SRC_ROOT = Path(__file__).resolve().parents[1]       # .../src
PROJECT_ROOT = Path(__file__).resolve().parents[2]   # .../
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from core.agent_runner import AgentRunner
from core.config import AgentConfig, EvaluationConfig
from core.evaluator import OnTheFlyEvaluator
from core.results_io import read_resume_state, resolve_output_path, write_csv_atomic
from ui.common import (
    END_TO_END_METRICS,
    GENERATION_METRICS,
    RETRIEVAL_METRICS,
    agent_metric_columns,
    available_metrics,
    chunk_count,
    margin_of_error,
    margin_of_error_observed,
    metric_latency_ms,
    numeric,
    resolve_col,
    PESSIMISTIC_STDEV,
)


# ---------------------------------------------------------------------------
# Metric catalog for the sidebar checkboxes
# default_on is only a fallback when evaluation.yaml has no metrics block;
# the UI initialises checkboxes from EvaluationConfig.metrics when available.
# ---------------------------------------------------------------------------
METRIC_CATALOG = [
    # (key, label, heavy_hint or None, default_on)
    ("context_precision", "Context Precision", "heavy · many LLM calls", False),
    ("context_recall", "Context Recall", "LLM", True),
    ("context_entities_recall", "Context Entities Recall", "LLM", True),
    ("context_relevance", "Context Relevance", "LLM", True),
    ("faithfulness", "Faithfulness", "heavy · LLM", True),
    ("response_groundedness", "Response Groundedness", "LLM", True),
    ("answer_accuracy", "Answer Accuracy", "LLM", True),
    ("factual_correctness", "Factual Correctness", "LLM", True),
    ("noise_sensitivity", "Noise Sensitivity", "very heavy · multi-step LLM", False),
    ("response_relevancy", "Response Relevancy", "heavy · embeddings + LLM", True),
    ("nonllm_string_similarity", "String Similarity", None, True),
    ("metric_bleu", "BLEU", None, True),
    ("metric_chrf", "CHRF", None, True),
    ("metric_rouge_l", "ROUGE-L", None, True),
    ("corpus_mrr", "MRR", None, True),
    ("corpus_map", "MAP", None, True),
    ("corpus_ndcg@1", "nDCG@1", None, True),
    ("corpus_ndcg@3", "nDCG@3", None, True),
    ("corpus_ndcg@5", "nDCG@5", None, True),
    ("corpus_ndcg@10", "nDCG@10", None, True),
    ("corpus_map@1", "MAP@1", None, True),
    ("corpus_map@3", "MAP@3", None, True),
    ("corpus_map@5", "MAP@5", None, True),
    ("corpus_map@10", "MAP@10", None, True),
]


# ---------------------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG On-the-Fly Evaluator",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.15rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #555;
        margin-bottom: 1.2rem;
    }
    .health-card {
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        color: white;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.12);
    }
    .health-label { font-size: 0.95rem; opacity: 0.9; margin-bottom: 0.25rem; }
    .health-value { font-size: 2rem; font-weight: 700; }
    .health-sub   { font-size: 0.8rem; opacity: 0.85; margin-top: 0.2rem; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Metric groupings
# ---------------------------------------------------------------------------




# z-scores for two-sided normal confidence intervals

# Most pessimistic stdev for scores bounded in [0, 1]








def format_eta(seconds: float) -> str:
    if seconds < 0 or np.isnan(seconds) or np.isinf(seconds):
        return "—"
    if seconds < 60:
        return f"{seconds:.0f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"




def _group_latency_cols(df: pd.DataFrame, metric_keys: Sequence[str]) -> List[str]:
    """Return latency column names that exist for the given metric keys."""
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
    """
    Build a per-row latency table:
      - agent_latency_ms
      - mean retrieval metric latency
      - mean generation metric latency
      - mean end-to-end metric latency
    """
    ret_lat = _group_latency_cols(df, list(RETRIEVAL_METRICS))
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


def build_type_means(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Mean of retrieval / generation / end-to-end *score* groups per question type.
    Returns long-form DataFrame suitable for a line/bar chart, or None.
    """
    if "type" not in df.columns or df["type"].isna().all():
        return None

    ret_m = available_metrics(df, RETRIEVAL_METRICS)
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
    if not rows:
        return None
    return pd.DataFrame(rows)


def render_latency_charts(
    df: pd.DataFrame, key_prefix: str = "live", log_y: Optional[bool] = None
) -> None:
    """Line chart of latencies + mean/median stats underneath.

    With ``log_y=None`` a checkbox is rendered to choose the axis scale; the live loop
    passes a fixed value instead because a widget created on every row would clash.
    """
    lat_df = build_latency_series(df)
    if lat_df.empty:
        return

    st.subheader("Latency over questions")
    if log_y is None:
        log_y = st.checkbox(
            "Logarithmic y-axis",
            key="lat_log_y",
            help="Toggle log scale on the latency axis (useful when values span orders of magnitude).",
        )
    fig = go.Figure()
    for col, name, color in [
        ("agent_ms", "Agent call", "#1f77b4"),
        ("retrieval_ms", "Retrieval metrics (mean)", "#2ca02c"),
        ("generation_ms", "Generation metrics (mean)", "#ff7f0e"),
        ("end_to_end_ms", "End-to-end metrics (mean)", "#d62728"),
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
        yaxis_type="log" if log_y else "linear",
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=40, b=40),
    )
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_lat_line")

    # Mean / median table
    stats_rows = []
    for col, label in [
        ("agent_ms", "Agent call"),
        ("retrieval_ms", "Retrieval metrics"),
        ("generation_ms", "Generation metrics"),
        ("end_to_end_ms", "End-to-end metrics"),
    ]:
        s = lat_df[col].dropna()
        if s.empty:
            continue
        stats_rows.append(
            {
                "latency type": label,
                "mean (ms)": float(s.mean()),
                "median (ms)": float(s.median()),
                "n": int(s.count()),
            }
        )
    if stats_rows:
        st.caption("Mean and median latency (current sample)")
        st.dataframe(
            pd.DataFrame(stats_rows).style.format(
                {"mean (ms)": "{:.1f}", "median (ms)": "{:.1f}"}
            ),
            width="stretch",
            hide_index=True,
        )


def render_type_metric_chart(df: pd.DataFrame, key_prefix: str = "live") -> None:
    """Scatter of mean scores vs sample size (n), coloured by question type."""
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
    # x = n, y = score, legend (color) = question type; symbol distinguishes groups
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
    )
    fig.update_traces(marker=dict(size=12))
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_type_means")

    st.caption("Sample sizes per type")
    st.dataframe(
        type_df[["type", "n", "retrieval", "generation", "end_to_end"]].style.format(
            {"retrieval": "{:.3f}", "generation": "{:.3f}", "end_to_end": "{:.3f}"}
        ),
        width="stretch",
        hide_index=True,
    )


def render_moe_metrics(n: int) -> float:
    """Update the live MoE metric cards only (no interactive widgets).

    Reads confidence from st.session_state["moe_confidence"] so the slider
    can live outside the evaluation loop with a stable key.
    Returns the current confidence level.
    """
    if "moe_confidence" not in st.session_state:
        st.session_state["moe_confidence"] = 0.95
    conf = float(st.session_state["moe_confidence"])
    moe = margin_of_error(n, conf)
    st.subheader("Margin of error (worst-case σ = 0.5)")
    st.caption(
        "Assumes scores in [0, 1] and the most pessimistic standard deviation (0.5). "
        "MoE = z · 0.5 / √n  at the selected confidence level."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Processed rows (n)", n)
    c2.metric("Confidence level", f"{conf * 100:.0f}%")
    c3.metric("Margin of error (±)", f"{moe:.4f}" if not np.isnan(moe) else "—")
    return conf


def render_moe_slider() -> float:
    """Stable confidence slider (must be rendered outside the evaluation loop).

    Using a fixed key prevents Streamlit from treating the control as a new
    widget on every row, which previously caused full-script restarts.
    """
    if "moe_confidence" not in st.session_state:
        st.session_state["moe_confidence"] = 0.95
    new_conf = st.select_slider(
        "Confidence level (MoE)",
        options=[0.80, 0.90, 0.95, 0.98, 0.99],
        value=st.session_state["moe_confidence"],
        format_func=lambda x: f"{x * 100:.0f}%",
        key="moe_conf",
        help="Changes update the confidence level and margin of error. "
             "Moving this while a run is in progress will interrupt the evaluation.",
    )
    st.session_state["moe_confidence"] = float(new_conf)
    return float(new_conf)


# ---------------------------------------------------------------------------
# Live evaluation runner
# ---------------------------------------------------------------------------
def run_live_evaluation(
    questions_df: pd.DataFrame,
    agent_cfg: AgentConfig,
    eval_cfg: EvaluationConfig,
    call_agent: bool,
    question_col: str,
    answer_col: str,
    confidence: float = 0.95,
) -> pd.DataFrame:
    n = len(questions_df)
    results: List[Dict[str, Any]] = []

    progress_bar = st.progress(0.0, text="Starting evaluation…")
    status = st.empty()
    moe_placeholder = st.empty()
    chart_placeholder = st.empty()
    latency_placeholder = st.empty()

    def on_progress(done: int, total: int, ev, elapsed: float) -> None:
        results.append(ev.to_flat_dict())
        q = ev.question
        rate = done / elapsed if elapsed > 0 else 0
        remaining = (total - done) / rate if rate > 0 else 0
        pct = done / total

        progress_bar.progress(
            pct,
            text=(
                f"{done}/{total}  ({pct * 100:.1f}%)  |  "
                f"elapsed {format_eta(elapsed)}  |  "
                f"ETA {format_eta(remaining)}"
            ),
        )
        status.info(
            f"**Last question:** {q[:80]}{'…' if len(q) > 80 else ''}\n\n"
            f"Agent success: {'✅' if ev.agent_success else '❌'}  ·  "
            f"Latency: {ev.agent_latency_ms:.0f} ms  ·  "
            f"Contexts: {len(ev.contexts)}"
        )

        live_df = pd.DataFrame(results)
        st.session_state["live_results"] = live_df

        metric_cols = [
            c
            for c in live_df.columns
            if c
            in list(RETRIEVAL_METRICS)
            + list(GENERATION_METRICS)
            + list(END_TO_END_METRICS)
            and live_df[c].notna().any()
        ]
        # Live MoE metrics only (no widgets) so the evaluation is not restarted
        conf_now = float(st.session_state.get("moe_confidence", confidence))
        with moe_placeholder.container():
            conf_now = render_moe_metrics(done)

        if metric_cols:
            means = live_df[metric_cols].mean(numeric_only=True).sort_values(
                ascending=False
            )
            display = pd.DataFrame(
                {
                    "metric": means.index,
                    "mean": means.values,
                }
            )
            # Attach per-metric MoE for the current n (uses live confidence)
            display["moe"] = margin_of_error(done, conf_now)
            with chart_placeholder.container():
                st.subheader("Live mean metric scores")
                # Color by value: lower → dark blue, higher → lighter blue
                fig = px.bar(
                    display,
                    x="metric",
                    y="mean",
                    error_y="moe",
                    color="mean",
                    color_continuous_scale=[
                        [0.0, "rgb(8, 48, 107)"],   # dark blue (low)
                        [0.5, "rgb(33, 113, 181)"],
                        [1.0, "rgb(198, 219, 239)"],  # light blue (high)
                    ],
                    title=f"Mean scores after {done} questions (± worst-case MoE)",
                    labels={"mean": "Mean score", "metric": "Metric"},
                    range_y=[0, 1.05],
                    range_color=[0, 1],
                )
                fig.update_layout(xaxis_tickangle=-35, height=360, coloraxis_colorbar=dict(title="Mean"))
                st.plotly_chart(fig, width="stretch", key=f"live_means_{done}")

        with latency_placeholder.container():
            render_latency_charts(
                live_df,
                key_prefix=f"live_{done}",
                log_y=bool(st.session_state.get("lat_log_y", False)),
            )

    evaluator = OnTheFlyEvaluator(
        agent=AgentRunner(agent_cfg) if call_agent else None,
        eval_config=eval_cfg,
        progress_callback=on_progress,
    )
    # The evaluator also computes the corpus-level ranking metrics at the end.
    result_df = evaluator.evaluate_dataframe(
        questions_df,
        question_col=question_col,
        answer_col=answer_col,
        call_agent=call_agent,
    )
    if evaluator.interrupted:
        status.warning(f"Stopped after {len(result_df)} of {n} question(s).")
    else:
        progress_bar.progress(1.0, text=f"Done — {n}/{n}")
        status.success(f"Finished evaluating {n} question(s).")
    return result_df



# ---------------------------------------------------------------------------
# Output path helper (mirrors CLI resolve_output_path)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Notebook-aligned tabs (Agent / Evaluation / Margin of Error)
# ---------------------------------------------------------------------------
EVALUATION_METRICS_CATALOG: List[Tuple[str, str]] = [
    ("BLEU", "metric_bleu"),
    ("CHRF", "metric_chrf"),
    ("ROUGE", "metric_rouge_l"),
    ("Context precision", "context_precision"),
    ("Context recall", "context_recall"),
    ("Context entities recall", "context_entities_recall"),
    ("Response relevancy", "response_relevancy"),
    ("Faithfulness", "faithfulness"),
    ("Answer accuracy", "answer_accuracy"),
    ("Context relevance", "context_relevance"),
    ("Response groundedness", "response_groundedness"),
    ("Factual correctness", "factual_correctness"),
    ("Noise sensitivity", "noise_sensitivity"),
    ("Non-LLM string similarity", "nonllm_string_similarity"),
    ("MRR", "corpus_mrr"),
    ("MAP", "corpus_map"),
    ("nDCG@1", "corpus_ndcg@1"),
    ("nDCG@3", "corpus_ndcg@3"),
    ("nDCG@5", "corpus_ndcg@5"),
    ("nDCG@10", "corpus_ndcg@10"),
    ("MAP@1", "corpus_map@1"),
    ("MAP@3", "corpus_map@3"),
    ("MAP@5", "corpus_map@5"),
    ("MAP@10", "corpus_map@10"),
]






def _prepare_results(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of a result frame with chunk_length derived when missing."""
    out = df.copy()
    if "chunk_length" not in out.columns and "generation_chunks" in out.columns:
        out["chunk_length"] = out["generation_chunks"].apply(chunk_count)
    return out






def _stats_table(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Overall mean / median / n for each column."""
    rows = []
    for c in cols:
        s = numeric(df, c).dropna()
        if s.empty:
            continue
        rows.append(
            {
                "metric": c,
                "mean": float(s.mean()),
                "median": float(s.median()),
                "n": int(s.count()),
            }
        )
    return pd.DataFrame(rows)


def _by_type_table(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Mean / median per question type (empty when there is no 'type' column)."""
    present = [c for c in cols if c in df.columns]
    if "type" not in df.columns or not present:
        return pd.DataFrame()
    num = df[present].apply(pd.to_numeric, errors="coerce")
    num["type"] = df["type"].astype(str)
    agg = num.groupby("type")[present].agg(["mean", "median"]).round(3)
    agg.columns = [f"{c}_{stat}" for c, stat in agg.columns]
    return agg.reset_index()


def _bar_by_type(df: pd.DataFrame, col: str, title: str, key: str) -> None:
    if "type" not in df.columns:
        return
    tmp = pd.DataFrame({"type": df["type"].astype(str), col: numeric(df, col)})
    means = tmp.groupby("type", as_index=False)[col].mean().dropna()
    if means.empty:
        return
    fig = px.bar(means, x="type", y=col, title=title, color="type")
    fig.update_layout(showlegend=False, height=320)
    st.plotly_chart(fig, width="stretch", key=key)


def _histogram(df: pd.DataFrame, col: str, title: str, key: str) -> None:
    s = numeric(df, col).dropna()
    if s.empty:
        return
    fig = px.histogram(s.to_frame(col), x=col, nbins=20, title=title)
    fig.update_layout(height=320)
    st.plotly_chart(fig, width="stretch", key=key)




def render_notebook_tabs(df: pd.DataFrame, key_prefix: str = "final") -> None:
    """Agent metrics / Evaluation metrics / Margin of Error tabs for a finished run."""
    if df is None or df.empty:
        return
    data = _prepare_results(df)
    st.subheader("Run analysis")
    tab_agent, tab_eval, tab_moe = st.tabs(
        ["🤖 Agent metrics", "📏 Evaluation metrics", "± Margin of Error"]
    )

    with tab_agent:
        agent_cols = agent_metric_columns(data)
        if not agent_cols:
            st.info("No agent latency / LLM-call / token columns found.")
        else:
            st.markdown("**Overall mean / median**")
            overall = _stats_table(data, list(agent_cols.values()))
            if not overall.empty:
                label_of = {v: k for k, v in agent_cols.items()}
                overall.insert(0, "label", overall["metric"].map(label_of))
                st.dataframe(overall, width="stretch", hide_index=True)
            by_type = _by_type_table(data, list(agent_cols.values()))
            if not by_type.empty:
                st.markdown("**Mean / median by question type**")
                st.dataframe(by_type, width="stretch", hide_index=True)
            for label, col in agent_cols.items():
                c1, c2 = st.columns(2)
                with c1:
                    _histogram(
                        data, col, f"Distribution of {label}",
                        key=f"{key_prefix}_agent_hist_{col}",
                    )
                with c2:
                    _bar_by_type(
                        data, col, f"Mean {label} by type",
                        key=f"{key_prefix}_agent_bar_{col}",
                    )

    with tab_eval:
        lat = metric_latency_ms(data)
        if lat is not None and lat.notna().any():
            st.markdown("**Metric / evaluation latency (per-row total, ms)**")
            lat_df = data.assign(metric_latency_ms=lat)
            st.dataframe(
                _stats_table(lat_df, ["metric_latency_ms"]),
                width="stretch",
                hide_index=True,
            )
            by_type = _by_type_table(lat_df, ["metric_latency_ms"])
            if not by_type.empty:
                st.dataframe(by_type, width="stretch", hide_index=True)
                _bar_by_type(
                    lat_df, "metric_latency_ms", "Mean metric latency (ms) by type",
                    key=f"{key_prefix}_eval_lat_bar",
                )
        chunk_col = resolve_col(data, "chunk_length", "n_contexts")
        if chunk_col:
            st.markdown("**Retrieved chunks**")
            st.dataframe(
                _stats_table(data, [chunk_col]), width="stretch", hide_index=True
            )
            by_type = _by_type_table(data, [chunk_col])
            if not by_type.empty:
                st.dataframe(by_type, width="stretch", hide_index=True)
                _bar_by_type(
                    data, chunk_col, f"Mean {chunk_col} by type",
                    key=f"{key_prefix}_eval_chunk_bar",
                )
        st.markdown("**Score metrics**")
        score_cols = [c for _, c in EVALUATION_METRICS_CATALOG if c in data.columns]
        overall = _stats_table(data, score_cols)
        if overall.empty:
            st.info("No evaluation score columns found.")
        else:
            name_of = {c: n for n, c in EVALUATION_METRICS_CATALOG}
            overall["metric"] = overall["metric"].map(lambda c: name_of.get(c, c))
            st.dataframe(overall, width="stretch", hide_index=True)
            by_type = _by_type_table(data, score_cols)
            if not by_type.empty:
                st.markdown("**Score metrics by question type**")
                st.dataframe(by_type, width="stretch", hide_index=True)

    with tab_moe:
        conf = st.select_slider(
            "Confidence level",
            options=[0.80, 0.90, 0.95, 0.98, 0.99],
            value=0.99,
            format_func=lambda x: f"{x * 100:.0f}%",
            key=f"{key_prefix}_moe_conf_tab",
            help="MoE = z · σ / √n using each metric's observed sample std "
            "(NaNs skipped). Falls back to σ = 0.5 when a metric has zero variance.",
        )
        rows = []
        for name, col in EVALUATION_METRICS_CATALOG:
            if col not in data.columns:
                continue
            series = numeric(data, col)
            n_valid = int(series.notna().sum())
            if n_valid == 0:
                continue
            std = float(series.std()) if n_valid > 1 else float("nan")
            sigma = PESSIMISTIC_STDEV if (np.isnan(std) or std == 0) else std
            rows.append(
                {
                    "metric": name,
                    "column": col,
                    "std": round(sigma, 4),
                    "n": n_valid,
                    "MoE": round(margin_of_error_observed(n_valid, conf, std), 4),
                }
            )
        if not rows:
            st.info("No evaluation metrics available for MoE calculation.")
        else:
            moe_df = pd.DataFrame(rows)
            st.dataframe(moe_df, width="stretch", hide_index=True)
            fig = px.bar(
                moe_df, x="metric", y="MoE",
                title=f"Margin of error at {conf * 100:.0f}% confidence",
                color="MoE", color_continuous_scale="Blues",
            )
            fig.update_layout(xaxis_tickangle=-35, height=400, showlegend=False)
            st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_moe_bar")


# ---------------------------------------------------------------------------
# Main Streamlit app
# ---------------------------------------------------------------------------
def main(default_questions: Optional[str] = None) -> None:
    st.markdown(
        '<p class="main-header">📊 RAG On-the-Fly Evaluator</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="sub-header">Call agent → score metrics → live progress & charts</p>',
        unsafe_allow_html=True,
    )

    # Guard against mid-run widget interactions restarting the evaluation.
    if "is_running" not in st.session_state:
        st.session_state["is_running"] = False
    if "moe_confidence" not in st.session_state:
        st.session_state["moe_confidence"] = 0.95

    # ---- Sidebar ----
    st.sidebar.header("Data & run controls")

    default_q = default_questions or ""
    questions_path = st.sidebar.text_input(
        "Questions CSV path",
        value=default_q,
        help="CSV must contain a 'question' column. 'answer' is used as gold reference when present.",
    )
    agent_cfg_path = st.sidebar.text_input(
        "Agent config",
        value=str(PROJECT_ROOT / "configs" / "agent.yaml"),
    )
    eval_cfg_path = st.sidebar.text_input(
        "Evaluation config",
        value=str(PROJECT_ROOT / "configs" / "evaluation.yaml"),
    )

    call_agent = st.sidebar.checkbox("Call agent on-the-fly", value=True)
    limit = st.sidebar.number_input(
        "Limit rows (0 = all remaining)",
        min_value=0,
        value=0,
        step=1,
        help=(
            "Without Continue this is the first N rows of the questions file. "
            "With Continue it is the number of *new* rows to evaluate from the resume point."
        ),
    )
    continue_run = st.sidebar.checkbox(
        "Continue from existing output",
        value=False,
        help=(
            "If the resolved output CSV already exists and has fewer rows than the "
            "questions CSV, resume from the next missing row and append."
        ),
    )
    out_dir = st.sidebar.text_input(
        "Output directory (optional)",
        value="",
        help="If set, the result is written inside this directory using the same filename as the questions file.",
    )
    question_col = st.sidebar.text_input("Question column", value="question")
    answer_col = st.sidebar.text_input("Answer / gold column", value="answer")

    # Metrics last in the sidebar
    st.sidebar.subheader("Metrics")
    # Initialise checkboxes from EvaluationConfig when possible
    try:
        eval_cfg_preview = EvaluationConfig.from_yaml(
            Path(eval_cfg_path), base_dir=PROJECT_ROOT
        )
        enabled_from_cfg = set(eval_cfg_preview.enabled_metric_names())
    except Exception:
        enabled_from_cfg = set()

    selected_metrics: List[str] = []
    for key, label, hint, default_on in METRIC_CATALOG:
        # Prefer config when it explicitly lists metrics; otherwise fall back to default_on
        if enabled_from_cfg:
            init = key in enabled_from_cfg
        else:
            init = default_on
        help_txt = hint if hint else None
        if st.sidebar.checkbox(label, value=init, key=f"m_{key}", help=help_txt):
            selected_metrics.append(key)

    # Confidence slider lives in the main area with a stable key so it does not
    # change identity on every evaluated row (which previously restarted the run).
    with st.expander("Margin of error settings", expanded=False):
        confidence = render_moe_slider()
    confidence = float(st.session_state.get("moe_confidence", 0.95))

    run_btn = st.sidebar.button(
        "▶ Run evaluation",
        type="primary",
        disabled=st.session_state.get("is_running", False),
    )
    if st.session_state.get("is_running", False):
        st.sidebar.warning("Evaluation in progress — wait for it to finish.")

    if not questions_path or not Path(questions_path).exists():
        st.info("Provide a valid path to a questions CSV in the sidebar.")
        return

    questions_path = Path(questions_path)
    try:
        df_full = pd.read_csv(questions_path)
    except Exception as exc:
        st.error(f"Could not read questions CSV: {exc}")
        return

    if question_col not in df_full.columns:
        st.error(f"Questions CSV is missing required column '{question_col}'.")
        return

    st.caption(
        f"Loaded **{len(df_full)}** questions from `{questions_path.name}` "
        f"· columns: {', '.join(df_full.columns[:12])}{'…' if len(df_full.columns) > 12 else ''}"
    )

    try:
        out_path = resolve_output_path(
            questions_path, Path(out_dir.strip()) if out_dir.strip() else None, as_dir=True
        )
    except ValueError as exc:
        st.error(str(exc))
        return
    st.caption(f"Output will be written to: `{out_path}`")

    # ---- Continue / limit selection (mirrors CLI) ----
    start_idx = 0
    existing_df: Optional[pd.DataFrame] = None
    if continue_run:
        try:
            existing_df, start_idx = read_resume_state(out_path, df_full, question_col)
        except (ValueError, OSError, pd.errors.ParserError) as exc:
            st.error(f"Cannot continue from existing output: {exc}")
            return
        if existing_df is not None and start_idx >= len(df_full):
            st.success("Output already contains all questions — nothing left to evaluate.")
            st.session_state["live_results"] = existing_df
            st.dataframe(existing_df.tail(20), width="stretch")
            render_notebook_tabs(existing_df, key_prefix="loaded")
            return

    questions_df = df_full.iloc[start_idx:].copy()
    if limit and limit > 0:
        questions_df = questions_df.head(int(limit)).copy()

    if questions_df.empty:
        st.warning("No questions left to process.")
        return

    st.info(
        f"Will process **{len(questions_df)}** row(s) "
        f"(input indices {start_idx} … {start_idx + len(questions_df) - 1})."
    )

    if not run_btn:
        # Show a preview of what would be processed
        st.subheader("Preview of rows that would be processed")
        st.dataframe(questions_df.head(15), width="stretch")
        stored = st.session_state.get("live_results")
        if isinstance(stored, pd.DataFrame) and not stored.empty:
            # Keep the analysis tabs visible when a widget (e.g. the MoE
            # confidence slider) triggers a rerun after a run has finished.
            render_notebook_tabs(stored, key_prefix="final")
        return

    # ---- Load configs & override metrics from checkboxes ----
    try:
        agent_cfg = AgentConfig.from_yaml(Path(agent_cfg_path))
        eval_cfg = EvaluationConfig.from_yaml(
            Path(eval_cfg_path), base_dir=PROJECT_ROOT
        )
        # The sidebar checkboxes decide which metrics run (also when none is ticked)
        eval_cfg.apply_metric_selection(
            {key: key in selected_metrics for key, *_ in METRIC_CATALOG}
        )
    except Exception as exc:
        st.error(f"Failed to load configs: {exc}")
        return

    # ---- Run ----
    # is_running flag prevents a second evaluation from being started if a
    # widget interaction causes a script re-run while the first is still going.
    if st.session_state.get("is_running", False):
        st.warning(
            "An evaluation is already in progress. "
            "Wait for it to finish (or refresh the page to abort)."
        )
        return

    st.session_state["is_running"] = True
    try:
        new_df = run_live_evaluation(
            questions_df=questions_df,
            agent_cfg=agent_cfg,
            eval_cfg=eval_cfg,
            call_agent=call_agent,
            question_col=question_col,
            answer_col=answer_col,
            confidence=float(confidence),
        )
    finally:
        st.session_state["is_running"] = False

    if existing_df is not None and len(existing_df) > 0:
        result_df = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        result_df = new_df

    write_csv_atomic(result_df, out_path)
    st.success(f"Wrote {len(result_df)} rows → `{out_path}`")
    st.session_state["live_results"] = result_df

    st.subheader("Result preview")
    st.dataframe(result_df.tail(20), width="stretch")
    render_latency_charts(result_df, key_prefix="final")
    render_notebook_tabs(result_df, key_prefix="final")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live RAG on-the-fly evaluator")
    parser.add_argument(
        "--questions",
        "-q",
        default=None,
        help="Default questions CSV path (also editable in the sidebar)",
    )
    # Streamlit passes its own args; only parse known ones after --
    args, _ = parser.parse_known_args()
    main(default_questions=args.questions)
