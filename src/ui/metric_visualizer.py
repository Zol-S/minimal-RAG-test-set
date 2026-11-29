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

Usage (from project root):
  streamlit run src/ui/metric_visualizer.py
  streamlit run src/ui/metric_visualizer.py -- --questions path/to/questions.csv
"""

from __future__ import annotations

import argparse
import sys
import time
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
from core.evaluator import OnTheFlyEvaluator, RowEvaluation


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
RETRIEVAL_METRICS = {
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
    "context_entities_recall": "Context Entities Recall",
    "context_relevance": "Context Relevance",
    "corpus_mrr": "MRR",
    "corpus_map": "MAP",
    "corpus_map@1": "MAP@1",
    "corpus_map@3": "MAP@3",
    "corpus_map@5": "MAP@5",
    "corpus_map@10": "MAP@10",
    "corpus_ndcg@1": "nDCG@1",
    "corpus_ndcg@3": "nDCG@3",
    "corpus_ndcg@5": "nDCG@5",
    "corpus_ndcg@10": "nDCG@10",
}

GENERATION_METRICS = {
    "faithfulness": "Faithfulness",
    "response_groundedness": "Response Groundedness",
    "answer_accuracy": "Answer Accuracy",
    "factual_correctness": "Factual Correctness",
    "metric_bleu": "BLEU",
    "metric_chrf": "CHRF",
    "metric_rouge_l": "ROUGE-L",
    "ragas_bleu": "RAGAS BLEU",
    "ragas_chrf": "RAGAS CHRF",
    "ragas_rouge": "RAGAS ROUGE",
}

END_TO_END_METRICS = {
    "noise_sensitivity": "Noise Sensitivity",
    "response_relevancy": "Response Relevancy",
    "nonllm_string_similarity": "String Similarity",
}

INVERT_FOR_HEALTH = {"noise_sensitivity"}

# z-scores for two-sided normal confidence intervals
CONFIDENCE_Z: Dict[float, float] = {
    0.80: 1.28155,
    0.90: 1.64485,
    0.95: 1.95996,
    0.98: 2.32635,
    0.99: 2.57583,
}

# Most pessimistic stdev for scores bounded in [0, 1]
PESSIMISTIC_STDEV = 0.5


def health_score(df: pd.DataFrame, metrics: List[str]) -> float:
    if not metrics:
        return float("nan")
    vals = []
    for m in metrics:
        if m not in df.columns:
            continue
        s = df[m].dropna()
        if s.empty:
            continue
        mean_val = float(s.mean())
        if m in INVERT_FOR_HEALTH:
            mean_val = 1.0 - mean_val
        vals.append(mean_val)
    return float(np.mean(vals)) if vals else float("nan")


def health_color(score: float) -> str:
    if np.isnan(score):
        return "#95a5a6"
    if score >= 0.75:
        return "#27ae60"
    if score >= 0.50:
        return "#f39c12"
    return "#e74c3c"


def available_metrics(df: pd.DataFrame, mapping: dict) -> List[str]:
    return [m for m in mapping if m in df.columns and df[m].notna().any()]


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


def margin_of_error(n: int, confidence: float = 0.95) -> float:
    """Worst-case MoE for a mean of [0,1] scores: z * 0.5 / sqrt(n)."""
    if n <= 0:
        return float("nan")
    z = CONFIDENCE_Z.get(confidence, 1.95996)
    return float(z * PESSIMISTIC_STDEV / np.sqrt(n))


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

    rows = []
    for qtype, grp in df.groupby("type", dropna=True):
        def _mean_group(metrics: List[str]) -> float:
            if not metrics:
                return float("nan")
            vals = []
            for m in metrics:
                s = grp[m].dropna()
                if not s.empty:
                    vals.append(float(s.mean()))
            return float(np.mean(vals)) if vals else float("nan")

        rows.append(
            {
                "type": str(qtype),
                "retrieval": _mean_group(ret_m),
                "generation": _mean_group(gen_m),
                "end_to_end": _mean_group(e2e_m),
                "n": len(grp),
            }
        )
    if not rows:
        return None
    return pd.DataFrame(rows)


def render_latency_charts(df: pd.DataFrame, key_prefix: str = "live") -> None:
    """Line chart of latencies + mean/median stats underneath."""
    lat_df = build_latency_series(df)
    if lat_df.empty:
        return

    st.subheader("Latency over questions")
    log_y = st.checkbox(
        "Logarithmic y-axis",
        value=False,
        key=f"{key_prefix}_lat_log_y",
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
    st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_lat_line")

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
            use_container_width=True,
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
    st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_type_means")

    st.caption("Sample sizes per type")
    st.dataframe(
        type_df[["type", "n", "retrieval", "generation", "end_to_end"]].style.format(
            {"retrieval": "{:.3f}", "generation": "{:.3f}", "end_to_end": "{:.3f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )


def render_moe_panel(n: int, confidence: float, key_prefix: str = "live") -> None:
    """Show current worst-case margin of error for the selected confidence level."""
    moe = margin_of_error(n, confidence)
    st.subheader("Margin of error (worst-case σ = 0.5)")
    st.caption(
        "Assumes scores in [0, 1] and the most pessimistic standard deviation (0.5). "
        f"MoE = z · 0.5 / √n  at the selected confidence level."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Processed rows (n)", n)
    c2.metric("Confidence level", f"{confidence * 100:.0f}%")
    c3.metric("Margin of error (±)", f"{moe:.4f}" if not np.isnan(moe) else "—")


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
    chart_placeholder = st.empty()
    latency_placeholder = st.empty()
    type_placeholder = st.empty()
    moe_placeholder = st.empty()
    log_placeholder = st.empty()

    agent = AgentRunner(agent_cfg)
    evaluator = OnTheFlyEvaluator(agent=agent, eval_config=eval_cfg)

    t0 = time.perf_counter()

    for i, (_, row) in enumerate(questions_df.iterrows()):
        q = str(row.get(question_col) or "")
        ref = str(row.get(answer_col) or "") if answer_col in row.index else ""
        extra = {
            k: row[k]
            for k in ("type", "source", "chapter")
            if k in row.index and pd.notna(row[k])
        }

        if call_agent:
            ev: RowEvaluation = evaluator.evaluate_row_sync(
                question=q,
                reference=ref,
                row_index=i,
                extra=extra,
            )
        else:
            from core.data_prep import extract_contexts, parse_generation_chunks

            gen_ans = str(row.get("generation_answer") or "")
            chunks = parse_generation_chunks(row.get("generation_chunks"))
            contexts = extract_contexts(chunks)
            ev = evaluator.evaluate_row_sync(
                question=q,
                reference=ref,
                precomputed_answer=gen_ans,
                precomputed_contexts=contexts,
                row_index=i,
                extra=extra,
            )

        results.append(ev.to_flat_dict())
        done = i + 1
        elapsed = time.perf_counter() - t0
        rate = done / elapsed if elapsed > 0 else 0
        remaining = (n - done) / rate if rate > 0 else 0
        pct = done / n

        progress_bar.progress(
            pct,
            text=(
                f"{done}/{n}  ({pct * 100:.1f}%)  |  "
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
        if metric_cols:
            means = live_df[metric_cols].mean(numeric_only=True).sort_values(
                ascending=False
            )
            display = pd.DataFrame(
                {
                    "metric": means.index,
                    "mean": means.values,
                    "confidence": [
                        live_df[f"{m}_confidence"].mean()
                        if f"{m}_confidence" in live_df
                        else np.nan
                        for m in means.index
                    ],
                    "margin_of_error": [
                        live_df[f"{m}_margin_of_error"].mean()
                        if f"{m}_margin_of_error" in live_df
                        else np.nan
                        for m in means.index
                    ],
                }
            )
            with chart_placeholder.container():
                fig = px.bar(
                    display,
                    x="metric",
                    y="mean",
                    error_y="margin_of_error",
                    title="Current mean scores (± margin of error)",
                    color="mean",
                    color_continuous_scale="RdYlGn",
                    range_y=[0, 1.05],
                )
                fig.update_layout(
                    xaxis_tickangle=-35, height=380, showlegend=False
                )
                st.plotly_chart(fig, use_container_width=True, key=f"live_bar_{done}")

        # Latency line chart + mean/median
        with latency_placeholder.container():
            render_latency_charts(live_df, key_prefix=f"live_{done}")

        # Scores by question type
        with type_placeholder.container():
            render_type_metric_chart(live_df, key_prefix=f"live_{done}")

        # Worst-case MoE for selected confidence
        with moe_placeholder.container():
            render_moe_panel(done, confidence, key_prefix=f"live_{done}")

        with log_placeholder.container():
            st.caption("Recent answers")
            tail = live_df[["question", "generation_answer", "agent_success"]].tail(5)
            st.dataframe(tail, use_container_width=True, hide_index=True)

    progress_bar.progress(1.0, text=f"Done – {n}/{n} questions evaluated")
    status.success(f"Evaluation finished in {format_eta(time.perf_counter() - t0)}")
    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Post-run visualisation
# ---------------------------------------------------------------------------
def render_results_dashboard(df: pd.DataFrame, confidence: float = 0.95) -> None:
    ret_m = available_metrics(df, RETRIEVAL_METRICS)
    gen_m = available_metrics(df, GENERATION_METRICS)
    e2e_m = available_metrics(df, END_TO_END_METRICS)

    h_ret = health_score(df, ret_m)
    h_gen = health_score(df, gen_m)
    h_e2e = health_score(df, e2e_m)

    st.subheader("Category health scores")
    c1, c2, c3 = st.columns(3)
    for col, label, score, metrics in [
        (c1, "Retrieval", h_ret, ret_m),
        (c2, "Generation", h_gen, gen_m),
        (c3, "End-to-end", h_e2e, e2e_m),
    ]:
        color = health_color(score)
        with col:
            st.markdown(
                f"""
                <div class="health-card" style="background:{color}">
                    <div class="health-label">{label}</div>
                    <div class="health-value">{score:.2f if not np.isnan(score) else "—"}</div>
                    <div class="health-sub">{len(metrics)} metrics</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.subheader("Mean scores with margin of error")
    rows = []
    for m in ret_m + gen_m + e2e_m:
        if m not in df.columns:
            continue
        s = df[m].dropna()
        if s.empty:
            continue
        mean = float(s.mean())
        conf = (
            float(df[f"{m}_confidence"].mean())
            if f"{m}_confidence" in df
            else np.nan
        )
        moe = (
            float(df[f"{m}_margin_of_error"].mean())
            if f"{m}_margin_of_error" in df
            else np.nan
        )
        rows.append({"metric": m, "mean": mean, "± margin": moe, "confidence": conf})
    if rows:
        summary_df = pd.DataFrame(rows)
        st.dataframe(
            summary_df.style.format(
                {"mean": "{:.3f}", "± margin": "±{:.3f}", "confidence": "{:.2f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )
        fig = px.bar(
            summary_df,
            x="metric",
            y="mean",
            error_y="± margin",
            title="Mean scores with margin of error",
            color="mean",
            color_continuous_scale="RdYlGn",
            range_y=[0, 1.05],
        )
        fig.update_layout(xaxis_tickangle=-40, height=420, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Latency charts (same as live view)
    render_latency_charts(df, key_prefix="results")

    # Scores by question type
    render_type_metric_chart(df, key_prefix="results")

    # Worst-case MoE panel
    render_moe_panel(len(df), confidence, key_prefix="results")

    if "agent_latency_ms" in df.columns:
        st.subheader("Agent latency distribution")
        st.metric("Mean agent latency (ms)", f"{df['agent_latency_ms'].mean():.0f}")
        fig_lat = px.histogram(
            df, x="agent_latency_ms", nbins=20, title="Agent latency distribution (ms)"
        )
        st.plotly_chart(fig_lat, use_container_width=True)

    st.subheader("Full results")
    st.dataframe(df, use_container_width=True, height=400)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download results CSV",
        data=csv_bytes,
        file_name="rag_evaluation_results.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(questions_path: Optional[str] = None) -> None:
    st.markdown(
        '<p class="main-header">📊 RAG On-the-Fly Evaluation Dashboard</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="sub-header">Call the agent live · evaluate enabled metrics · '
        "track progress, confidence & margin of error</p>",
        unsafe_allow_html=True,
    )

    st.sidebar.header("Configuration")

    default_q = questions_path or str(PROJECT_ROOT / "sample_questions.csv")
    q_path = st.sidebar.text_input("Questions CSV path", value=default_q)
    agent_yaml = st.sidebar.text_input(
        "Agent config", value=str(PROJECT_ROOT / "configs" / "agent.yaml")
    )
    eval_yaml = st.sidebar.text_input(
        "Evaluation config", value=str(PROJECT_ROOT / "configs" / "evaluation.yaml")
    )

    # Load configs early so metric checkboxes can use evaluation.yaml defaults
    agent_cfg = AgentConfig.from_yaml(agent_yaml) if Path(agent_yaml).exists() else None
    eval_cfg = (
        EvaluationConfig.from_yaml(eval_yaml) if Path(eval_yaml).exists() else None
    )

    st.sidebar.subheader("Metrics")
    # Initialise from EvaluationConfig.metrics when available, else catalog defaults
    metric_defaults = {}
    if eval_cfg is not None and getattr(eval_cfg, "metrics", None):
        for key, label, hint, _ in METRIC_CATALOG:
            metric_defaults[key] = bool(eval_cfg.metrics.get(key, True))
    else:
        for key, label, hint, default_on in METRIC_CATALOG:
            metric_defaults[key] = default_on

    selected_metrics = []
    for key, label, hint, _ in METRIC_CATALOG:
        help_txt = hint if hint else None
        on = st.sidebar.checkbox(
            label,
            value=metric_defaults.get(key, True),
            key=f"metric_{key}",
            help=help_txt,
        )
        if on:
            selected_metrics.append(key)

    call_agent = st.sidebar.checkbox("Call agent on-the-fly", value=True)
    limit = st.sidebar.number_input("Limit rows (0 = all)", min_value=0, value=0, step=1)
    continue_run = st.sidebar.checkbox("Continue from existing output", value=False)
    out_dir = st.sidebar.text_input("Output directory (optional)", value="")
    conf_level = st.sidebar.selectbox(
        "Confidence level (MoE)",
        options=[0.80, 0.90, 0.95, 0.98, 0.99],
        index=2,
        format_func=lambda x: f"{x*100:.0f}%",
    )

    question_col = st.sidebar.text_input("Question column", value="question")
    answer_col = st.sidebar.text_input("Answer (gold) column", value="answer")

    run = st.sidebar.button("▶ Run evaluation", type="primary")

    if not run:
        if "live_results" in st.session_state and not st.session_state["live_results"].empty:
            st.info("Previous live results still in session. Re-run or clear and start again.")
            render_results_dashboard(st.session_state["live_results"], confidence=conf_level)
        return

    if not Path(q_path).exists():
        st.error(f"Questions file not found: {q_path}")
        return
    if agent_cfg is None:
        st.error(f"Agent config not found or invalid: {agent_yaml}")
        return
    if eval_cfg is None:
        st.error(f"Evaluation config not found or invalid: {eval_yaml}")
        return

    # Apply sidebar metric selection onto the eval config
    eval_cfg.metrics = {k: (k in selected_metrics) for k, _, _, _ in METRIC_CATALOG}

    questions_df = pd.read_csv(q_path)
    if limit and limit > 0:
        questions_df = questions_df.head(int(limit))

    if continue_run and out_dir:
        out_path = Path(out_dir) / Path(q_path).name
        if out_path.exists():
            existing = pd.read_csv(out_path)
            # Resume from next missing row by question text if possible
            if question_col in existing.columns and question_col in questions_df.columns:
                done_qs = set(existing[question_col].astype(str))
                questions_df = questions_df[
                    ~questions_df[question_col].astype(str).isin(done_qs)
                ]
                st.info(f"Continuing: {len(questions_df)} remaining questions")

    if questions_df.empty:
        st.warning("No questions left to process.")
        return

    with st.spinner("Running evaluation…"):
        results_df = run_live_evaluation(
            questions_df=questions_df,
            agent_cfg=agent_cfg,
            eval_cfg=eval_cfg,
            call_agent=call_agent,
            question_col=question_col,
            answer_col=answer_col,
            confidence=conf_level,
        )

    # Persist if requested
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        out_path = Path(out_dir) / Path(q_path).name
        if continue_run and out_path.exists():
            prev = pd.read_csv(out_path)
            results_df = pd.concat([prev, results_df], ignore_index=True)
        results_df.to_csv(out_path, index=False)
        st.success(f"Wrote {out_path}")

    st.session_state["live_results"] = results_df
    render_results_dashboard(results_df, confidence=conf_level)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG on-the-fly Streamlit evaluator")
    parser.add_argument(
        "--questions", "-q", default=None, help="Default questions CSV path"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(questions_path=args.questions)
