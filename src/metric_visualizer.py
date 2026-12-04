"""
Streamlit Dashboard for RAG Evaluation Metrics
Works with the unified FAISS evaluation CSV (single file containing
generation metrics, retrieval metrics, LLM-as-a-Judge scores, and
string-similarity scores).

Health scores are computed for three failure-mode categories:
  1. Retrieval
  2. Generation
  3. End-to-end

Usage:
  streamlit run metric_visualizer.py -- --csv path/to/evaluation.csv
  # or
  python metric_visualizer.py --csv path/to/evaluation.csv
"""

import argparse
from statistics import NormalDist
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ---------------------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Metric Visualizer",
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
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        height: 46px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 8px 8px 0 0;
        padding: 8px 14px;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Metric groupings (exactly as requested)
# ---------------------------------------------------------------------------
RETRIEVAL_METRICS = {
    "context_precision": "Context Precision (irrelevant chunks)",
    "context_recall": "Context Recall (missing relevant chunks)",
    "context_entities_recall": "Context Entities Recall (missing key entities)",
    "context_relevance": "Context Relevance (overall)",
    "corpus_mrr": "MRR (ranking of first relevant doc)",
    "corpus_map": "MAP (mean average precision)",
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
    "faithfulness": "Faithfulness (hallucination / unsupported claims)",
    "response_groundedness": "Response Groundedness",
    "answer_accuracy": "Answer Accuracy",
    "factual_correctness": "Factual Correctness",
    "metric_bleu": "BLEU",
    "metric_chrf": "CHRF",
    "metric_rouge_l": "ROUGE-L",
    # also expose ragas variants if present
    "ragas_bleu": "RAGAS BLEU",
    "ragas_chrf": "RAGAS CHRF",
    "ragas_rouge": "RAGAS ROUGE",
}

END_TO_END_METRICS = {
    "noise_sensitivity": "Noise Sensitivity (impact of irrelevant context)",
    "response_relevancy": "Response Relevancy",
    "nonllm_string_similarity": "Semantic / String Similarity",
}

# Metrics where *lower* is better → invert for health score
INVERT_FOR_HEALTH = {"noise_sensitivity"}

CATEGORY_COLORS = {
    "Retrieval": "#2ecc71",
    "Generation": "#3498db",
    "End-to-end": "#9b59b6",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Coerce every metric-like column to numeric
    metric_like = [
        c
        for c in df.columns
        if any(
            c.startswith(p)
            for p in (
                "metric_",
                "corpus_",
                "context_",
                "noise_",
                "response_",
                "faithfulness",
                "answer_",
                "factual_",
                "nonllm_",
                "ragas_",
                "generation_",
                "input_token",
                "output_token",
                "elapsed_time",
            )
        )
        or c
        in (
            "input_token_count",
            "output_token_count",
            "elapsed_time",
            "generation_llm_calls",
            "generation_input_tokens",
            "generation_output_tokens",
            "generation_latency_s",
            "agent_latency_ms",
            "llm_calls",
            "input_tokens",
            "output_tokens",
            "latency_s",
            "n_contexts",
            "chunk_length",
        )
    ]
    for c in metric_like:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Keep type as categorical with observed order
    if "type" in df.columns:
        order = df["type"].value_counts().index.tolist()
        df["type"] = pd.Categorical(df["type"], categories=order, ordered=True)

    # Derive chunk_length from generation_chunks when missing (notebook convention)
    if "chunk_length" not in df.columns and "generation_chunks" in df.columns:
        import ast

        def _chunk_len(val):
            if isinstance(val, (list, tuple)):
                return len(val)
            if isinstance(val, str):
                try:
                    parsed = ast.literal_eval(val)
                    return len(parsed) if isinstance(parsed, (list, tuple)) else 0
                except (ValueError, SyntaxError):
                    return 0
            return 0

        df["chunk_length"] = df["generation_chunks"].apply(_chunk_len)

    return df


def available_metrics(df: pd.DataFrame, mapping: dict) -> list[str]:
    """Return only columns that exist and have at least one non-null value."""
    return [m for m in mapping if m in df.columns and df[m].notna().any()]


def health_score(df: pd.DataFrame, metrics: list[str]) -> float:
    """
    Mean of available metrics (after optional inversion).
    Returns NaN if nothing is usable.
    """
    if not metrics:
        return float("nan")
    vals = []
    for m in metrics:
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


def mean_median_table(df: pd.DataFrame, cols: list[str], group_col: str = "type") -> pd.DataFrame:
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.DataFrame()
    agg = {c: ["mean", "median"] for c in present}
    summary = df.groupby(group_col, observed=True)[present].agg(agg).round(3)
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    return summary.reset_index()


def overall_mean_median(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Overall (ungrouped) mean and median for the given columns."""
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.DataFrame()
    rows = []
    for c in present:
        s = df[c].dropna()
        if s.empty:
            continue
        rows.append(
            {
                "metric": c,
                "mean": round(float(s.mean()), 3),
                "median": round(float(s.median()), 3),
                "n": int(s.count()),
            }
        )
    return pd.DataFrame(rows)


def create_histogram(df: pd.DataFrame, metric: str, title: str | None = None):
    """Simple histogram for a single numeric column."""
    if metric not in df.columns:
        return go.Figure()
    s = df[metric].dropna()
    if s.empty:
        return go.Figure()
    fig = px.histogram(
        s,
        x=metric,
        nbins=min(30, max(10, int(len(s) ** 0.5) * 2)),
        title=title or f"Distribution of {metric}",
        color_discrete_sequence=["#3498db"],
    )
    fig.update_layout(
        xaxis_title=metric.replace("_", " ").title(),
        yaxis_title="Count",
        height=340,
        showlegend=False,
    )
    # mean / median reference lines
    mean_v, med_v = float(s.mean()), float(s.median())
    fig.add_vline(x=mean_v, line_dash="dash", line_color="#e74c3c", annotation_text=f"mean={mean_v:.2f}")
    fig.add_vline(x=med_v, line_dash="dot", line_color="#2ecc71", annotation_text=f"median={med_v:.2f}")
    return fig


def create_bar_by_type(df: pd.DataFrame, metric: str, title: str):
    means = df.groupby("type", observed=True)[metric].mean().reset_index()
    fig = px.bar(
        means,
        x="type",
        y=metric,
        title=title,
        color="type",
        color_discrete_sequence=px.colors.qualitative.Set2,
        text_auto=".3f",
    )
    fig.update_layout(
        xaxis_title="Question Type",
        yaxis_title=metric.replace("_", " ").title(),
        showlegend=False,
        height=380,
        xaxis_tickangle=-30,
    )
    fig.update_traces(textposition="outside")
    return fig


def create_box_by_type(df: pd.DataFrame, metrics: list[str], title: str):
    present = [m for m in metrics if m in df.columns]
    if not present:
        return go.Figure()
    melted = df.melt(id_vars=["type"], value_vars=present, var_name="metric", value_name="value")
    fig = px.box(
        melted,
        x="type",
        y="value",
        color="metric",
        title=title,
        points="outliers",
        color_discrete_sequence=px.colors.qualitative.Pastel,
    )
    fig.update_layout(
        xaxis_title="Question Type",
        yaxis_title="Score",
        height=420,
        legend_title="Metric",
        xaxis_tickangle=-30,
    )
    return fig


def create_heatmap(df: pd.DataFrame, metrics: list[str], title: str):
    present = [m for m in metrics if m in df.columns]
    if not present:
        return go.Figure()
    means = df.groupby("type", observed=True)[present].mean().T
    fig = px.imshow(
        means,
        labels=dict(x="Question Type", y="Metric", color="Mean Score"),
        x=means.columns.astype(str),
        y=means.index,
        color_continuous_scale="RdYlGn",
        aspect="auto",
        title=title,
        text_auto=".2f",
        zmin=0,
        zmax=1,
    )
    fig.update_layout(height=max(320, 28 * len(present)))
    return fig


def create_radar(df: pd.DataFrame, metrics: list[str], title: str):
    present = [m for m in metrics if m in df.columns][:8]  # keep readable
    if not present:
        return go.Figure()
    means = df.groupby("type", observed=True)[present].mean()
    fig = go.Figure()
    for t in means.index:
        r = means.loc[t].values.tolist()
        fig.add_trace(
            go.Scatterpolar(
                r=r + [r[0]],
                theta=present + [present[0]],
                fill="toself",
                name=str(t),
            )
        )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title=title,
        height=520,
        showlegend=True,
    )
    return fig


# ---------------------------------------------------------------------------
# Margin of error (actual sample std, notebook-compatible)
# ---------------------------------------------------------------------------
CONFIDENCE_Z = {
    0.80: 1.28155,
    0.90: 1.64485,
    0.95: 1.95996,
    0.98: 2.32635,
    0.99: 2.57583,
}


def margin_of_error(n: int | float, confidence: float = 0.95, std: float = 0.5) -> float:
    """MoE for a [0,1]-valued score / proportion using sample std (or conservative 0.5)."""
    if not (0 < confidence < 1):
        raise ValueError("confidence must be between 0 and 1 (exclusive)")
    if n <= 0:
        raise ValueError("n must be positive")
    if std < 0:
        raise ValueError("std must be non-negative")
    z = CONFIDENCE_Z.get(confidence)
    if z is None:
        z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    return float(z * std / (n ** 0.5))


# Notebook evaluation metric catalog (display name -> column)
EVALUATION_METRICS_CATALOG = [
    {"name": "BLEU", "variable": "metric_bleu"},
    {"name": "CHRF", "variable": "metric_chrf"},
    {"name": "ROUGE", "variable": "metric_rouge_l"},
    {"name": "Context precision", "variable": "context_precision"},
    {"name": "Context recall", "variable": "context_recall"},
    {"name": "Context entities recall", "variable": "context_entities_recall"},
    {"name": "Response relevancy", "variable": "response_relevancy"},
    {"name": "Faithfulness", "variable": "faithfulness"},
    {"name": "Answer accuracy", "variable": "answer_accuracy"},
    {"name": "Context relevance", "variable": "context_relevance"},
    {"name": "Response groundedness", "variable": "response_groundedness"},
    {"name": "Factual correctness", "variable": "factual_correctness"},
    {"name": "Noise sensitivity", "variable": "noise_sensitivity"},
    {"name": "Non-LLM string similarity", "variable": "nonllm_string_similarity"},
    {"name": "MRR", "variable": "corpus_mrr"},
    {"name": "MAP", "variable": "corpus_map"},
    {"name": "nDCG@1", "variable": "corpus_ndcg@1"},
    {"name": "nDCG@3", "variable": "corpus_ndcg@3"},
    {"name": "nDCG@5", "variable": "corpus_ndcg@5"},
    {"name": "nDCG@10", "variable": "corpus_ndcg@10"},
    {"name": "MAP@1", "variable": "corpus_map@1"},
    {"name": "MAP@3", "variable": "corpus_map@3"},
    {"name": "MAP@5", "variable": "corpus_map@5"},
    {"name": "MAP@10", "variable": "corpus_map@10"},
]


def _resolve_col(df: pd.DataFrame, *candidates: str) -> str | None:
    """Return the first candidate column that exists and has data."""
    for c in candidates:
        if c in df.columns and df[c].notna().any():
            return c
    return None



def metric_latency_ms(df: pd.DataFrame) -> pd.Series | None:
    """Per-row total metric/evaluation latency in ms.

    Sums the per-metric ``<metric>_latency_ms`` columns written by
    ``core.evaluator`` (agent latency is excluded). Rows with no metric
    latency recorded are NaN.
    """
    cols = [
        c for c in df.columns
        if c.endswith("_latency_ms") and c != "agent_latency_ms"
    ]
    if not cols:
        return None
    vals = df[cols].apply(pd.to_numeric, errors="coerce")
    if not vals.notna().any().any():
        return None
    return vals.sum(axis=1, min_count=1)


def agent_metric_columns(df: pd.DataFrame) -> dict[str, str]:
    """Map display label -> actual column name, supporting notebook + visualizer schemas."""
    mapping = {}
    lat = _resolve_col(df, "agent_latency_ms", "generation_latency_s")
    if lat:
        mapping["Agent latency"] = lat
    calls = _resolve_col(df, "llm_calls", "generation_llm_calls")
    if calls:
        mapping["LLM calls"] = calls
    inp = _resolve_col(df, "input_tokens", "generation_input_tokens", "input_token_count")
    if inp:
        mapping["Input tokens"] = inp
    out = _resolve_col(df, "output_tokens", "generation_output_tokens", "output_token_count")
    if out:
        mapping["Output tokens"] = out
    return mapping


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------
def main(csv_path: str | None = None):
    st.markdown(
        '<p class="main-header">📊 RAG Evaluation Metrics Dashboard</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="sub-header">Health scores & detailed analysis for Retrieval, Generation, and End-to-end failure modes</p>',
        unsafe_allow_html=True,
    )

    # ---- Sidebar: file + filters ----
    st.sidebar.header("Data & Filters")

    # Prefer CLI / function argument; fall back to common locations
    default_candidates = [
        Path(csv_path) if csv_path else None,
        Path("/home/workdir/attachments/faiss_evaluated_202611260954_202611261139.csv"),
        Path("faiss_evaluated.csv"),
        Path("../data/evaluations/faiss_evaluated.csv"),
        Path("data/evaluations/faiss_evaluated.csv"),
    ]
    existing = [p for p in default_candidates if p is not None and p.exists()]
    default_path = str(existing[0]) if existing else (csv_path or "")

    csv_path_ui = st.sidebar.text_input("Path to evaluation CSV", value=default_path)
    if not csv_path_ui or not Path(csv_path_ui).exists():
        st.error(
            "Please provide a valid path to the evaluation CSV.\n\n"
            "Pass it as a CLI argument:\n"
            "  streamlit run metric_visualizer.py -- --csv path/to/file.csv"
        )
        st.stop()

    df = load_data(csv_path_ui)

    all_types = list(df["type"].cat.categories) if hasattr(df["type"], "cat") else sorted(df["type"].unique())
    selected_types = st.sidebar.multiselect(
        "Question types",
        options=all_types,
        default=all_types,
    )
    if not selected_types:
        st.warning("Select at least one question type.")
        st.stop()

    df_f = df[df["type"].isin(selected_types)].copy()

    show_raw = st.sidebar.checkbox("Show full raw tables in explorer", value=False)

    # ---- Resolve which metrics actually exist ----
    ret_m = available_metrics(df_f, RETRIEVAL_METRICS)
    gen_m = available_metrics(df_f, GENERATION_METRICS)
    e2e_m = available_metrics(df_f, END_TO_END_METRICS)

    # Prefer the non-ragas string metrics for generation when both exist
    # (already handled by order in the dict; both can still appear)

    # ---- Health scores (top of page) ----
    h_ret = health_score(df_f, ret_m)
    h_gen = health_score(df_f, gen_m)
    h_e2e = health_score(df_f, e2e_m)

    st.subheader("Category Health Scores")
    st.caption(
        "Higher is better (0–1). Noise sensitivity is inverted (1 − score) so that higher still means healthier."
    )

    c1, c2, c3 = st.columns(3)
    for col, label, score, metrics in [
        (c1, "Retrieval", h_ret, ret_m),
        (c2, "Generation", h_gen, gen_m),
        (c3, "End-to-end", h_e2e, e2e_m),
    ]:
        color = health_color(score)
        score_display = f"{score:.2f}" if not np.isnan(score) else "N/A"
        with col:
            st.markdown(
                f"""
                <div class="health-card" style="background: linear-gradient(135deg, {color} 0%, {color}cc 100%);">
                    <div class="health-label">{label} Health</div>
                    <div class="health-value">{score_display}</div>
                    <div class="health-sub">{len(metrics)} metrics averaged</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")  # spacer

    # Quick aggregates
    st.subheader("Run Overview (selected types)")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric("Questions", len(df_f))
    with k2:
        st.metric(
            "Avg Input Tokens",
            f"{df_f['input_token_count'].mean():.0f}" if "input_token_count" in df_f else "—",
        )
    with k3:
        st.metric(
            "Avg Output Tokens",
            f"{df_f['output_token_count'].mean():.0f}" if "output_token_count" in df_f else "—",
        )
    with k4:
        st.metric(
            "Avg Latency (s)",
            f"{df_f['generation_latency_s'].mean():.2f}" if "generation_latency_s" in df_f else "—",
        )
    with k5:
        st.metric(
            "Avg LLM Calls",
            f"{df_f['generation_llm_calls'].mean():.1f}" if "generation_llm_calls" in df_f else "—",
        )

    # Overall mean / median for evaluation metrics + cost columns
    all_eval_metrics = ret_m + gen_m + e2e_m
    cost_cols = [
        c
        for c in [
            "input_token_count",
            "output_token_count",
            "generation_input_tokens",
            "generation_output_tokens",
            "generation_latency_s",
            "generation_llm_calls",
            "elapsed_time",
        ]
        if c in df_f.columns
    ]
    # Optional tool-call style columns if present
    tool_like = [c for c in df_f.columns if "tool" in c.lower() and "call" in c.lower()]
    cost_cols = list(dict.fromkeys(cost_cols + tool_like))

    st.subheader("Overall Mean / Median (all selected rows)")
    col_a, col_b = st.columns(2)
    with col_a:
        st.caption("Evaluation metrics")
        overall_eval = overall_mean_median(df_f, all_eval_metrics)
        if not overall_eval.empty:
            st.dataframe(overall_eval, use_container_width=True, hide_index=True)
        else:
            st.info("No evaluation metrics available.")
    with col_b:
        st.caption("Tokens, LLM/tool calls, latency")
        overall_cost = overall_mean_median(df_f, cost_cols)
        if not overall_cost.empty:
            st.dataframe(overall_cost, use_container_width=True, hide_index=True)
        else:
            st.info("No cost / token columns available.")

    # ---- Tabs ----
    tab_overview, tab_ret, tab_gen, tab_e2e, tab_gen_cost, tab_agent, tab_eval, tab_moe, tab_explorer = st.tabs(
        [
            "📈 Overview by Type",
            "🔍 Retrieval Failure Modes",
            "🧠 Generation Failure Modes",
            "🔗 End-to-End",
            "⚙️ Generation Cost & Latency",
            "🤖 Agent metrics",
            "📏 Evaluation metrics",
            "± Margin of Error",
            "📋 Data Explorer",
        ]
    )

    # ------------------------------------------------------------------
    # Overview
    # ------------------------------------------------------------------
    with tab_overview:
        st.header("Average Scores by Question Type & Failure Mode")

        # Compact health per type
        st.subheader("Health Score per Question Type")
        rows = []
        for t in selected_types:
            sub = df_f[df_f["type"] == t]
            rows.append(
                {
                    "type": t,
                    "Retrieval": health_score(sub, ret_m),
                    "Generation": health_score(sub, gen_m),
                    "End-to-end": health_score(sub, e2e_m),
                    "n": len(sub),
                }
            )
        health_by_type = pd.DataFrame(rows).set_index("type").round(3)
        st.dataframe(health_by_type, use_container_width=True)

        # Stage-level mean/median of the metrics that belong to each failure mode
        st.subheader("Mean / Median by Failure Mode Stage")
        stage_rows = []
        for stage_name, stage_metrics in [
            ("Retrieval", ret_m),
            ("Generation", gen_m),
            ("End-to-end", e2e_m),
        ]:
            for m in stage_metrics:
                if m not in df_f.columns:
                    continue
                s = df_f[m].dropna()
                if s.empty:
                    continue
                stage_rows.append(
                    {
                        "stage": stage_name,
                        "metric": m,
                        "mean": round(float(s.mean()), 3),
                        "median": round(float(s.median()), 3),
                        "n": int(s.count()),
                    }
                )
        if stage_rows:
            st.dataframe(
                pd.DataFrame(stage_rows),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No stage metrics available.")

        # Heatmap of the three health scores
        fig_h = px.imshow(
            health_by_type[["Retrieval", "Generation", "End-to-end"]].T,
            labels=dict(x="Question Type", y="Category", color="Health"),
            color_continuous_scale="RdYlGn",
            aspect="auto",
            title="Health Scores by Type × Category",
            text_auto=".2f",
            zmin=0,
            zmax=1,
        )
        fig_h.update_layout(height=280)
        st.plotly_chart(fig_h, use_container_width=True, key="overview_health_heatmap")

        # Key metric bars
        st.subheader("Selected Key Metrics")
        key_metrics = [
            m
            for m in [
                "context_precision",
                "context_recall",
                "faithfulness",
                "answer_accuracy",
                "response_relevancy",
                "metric_bleu",
            ]
            if m in df_f.columns
        ]
        cols = st.columns(3)
        for i, m in enumerate(key_metrics):
            with cols[i % 3]:
                st.plotly_chart(
                    create_bar_by_type(df_f, m, m.replace("_", " ").title()),
                    use_container_width=True,
                    key=f"overview_bar_{m}",
                )

        if key_metrics:
            st.subheader("Key Metric Distributions")
            cols_h = st.columns(3)
            for i, m in enumerate(key_metrics):
                with cols_h[i % 3]:
                    st.plotly_chart(
                        create_histogram(df_f, m, m.replace("_", " ").title()),
                        use_container_width=True,
                        key=f"overview_hist_{m}",
                    )

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    with tab_ret:
        st.header("Retrieval Failure Modes")
        st.markdown(
            """
            | Metric | What a low score indicates |
            |--------|---------------------------|
            | **Context precision** | Too many irrelevant chunks retrieved |
            | **Context recall** | Missing relevant chunks |
            | **Context entities recall** | Missing key entities from the ground-truth answer |
            | **Context relevance** | Overall low relevance of retrieved context |
            | **MRR / MAP / nDCG@k** | Poor ranking quality of relevant documents |
            """
        )

        if not ret_m:
            st.warning("No retrieval metrics found in the CSV.")
        else:
            st.subheader("Overall Mean / Median")
            st.dataframe(overall_mean_median(df_f, ret_m), use_container_width=True, hide_index=True)
            st.subheader("Mean / Median by Question Type")
            st.dataframe(mean_median_table(df_f, ret_m), use_container_width=True, hide_index=True)

            st.plotly_chart(
                create_heatmap(df_f, ret_m, "Mean Retrieval Scores by Type × Metric"),
                use_container_width=True,
                key="ret_heatmap",
            )

            # Core vs ranking split for readability
            core_ret = [m for m in ret_m if m.startswith("context_")]
            rank_ret = [m for m in ret_m if m.startswith("corpus_")]

            if core_ret:
                st.subheader("Context Quality Metrics")
                st.plotly_chart(
                    create_box_by_type(df_f, core_ret, "Context Metrics Distribution"),
                    use_container_width=True,
                    key="ret_context_box",
                )
                st.plotly_chart(
                    create_radar(df_f, core_ret, "Radar – Context Metrics by Type"),
                    use_container_width=True,
                    key="ret_context_radar",
                )

            if rank_ret:
                st.subheader("Ranking Metrics")
                st.plotly_chart(
                    create_box_by_type(df_f, rank_ret, "Ranking Metrics Distribution"),
                    use_container_width=True,
                    key="ret_rank_box",
                )

            # Individual bars
            st.subheader("Per-Metric Breakdown")
            cols = st.columns(3)
            for i, m in enumerate(ret_m):
                with cols[i % 3]:
                    st.plotly_chart(
                        create_bar_by_type(df_f, m, RETRIEVAL_METRICS.get(m, m)),
                        use_container_width=True,
                        key=f"ret_bar_{m}",
                    )

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    with tab_gen:
        st.header("Generation Failure Modes")
        st.markdown(
            """
            | Metric | What a low score indicates |
            |--------|---------------------------|
            | **Faithfulness** | Hallucinations / claims not supported by context |
            | **Response groundedness** | Answer not grounded in retrieved context |
            | **Answer accuracy** | Answer does not match the reference |
            | **Factual correctness** | Factual errors relative to reference |
            | **BLEU / CHRF / ROUGE** | Low n-gram / character / LCS overlap with reference |
            """
        )

        if not gen_m:
            st.warning("No generation metrics found in the CSV.")
        else:
            st.subheader("Overall Mean / Median")
            st.dataframe(overall_mean_median(df_f, gen_m), use_container_width=True, hide_index=True)
            st.subheader("Mean / Median by Question Type")
            st.dataframe(mean_median_table(df_f, gen_m), use_container_width=True, hide_index=True)

            st.plotly_chart(
                create_heatmap(df_f, gen_m, "Mean Generation Scores by Type × Metric"),
                use_container_width=True,
                key="gen_heatmap",
            )

            llm_judge = [
                m
                for m in gen_m
                if m in ("faithfulness", "response_groundedness", "answer_accuracy", "factual_correctness")
            ]
            string_m = [m for m in gen_m if m.startswith(("metric_", "ragas_"))]

            if llm_judge:
                st.subheader("LLM-as-a-Judge Metrics")
                st.plotly_chart(
                    create_box_by_type(df_f, llm_judge, "LLM-Judge Distributions"),
                    use_container_width=True,
                    key="gen_llm_box",
                )
                st.plotly_chart(
                    create_radar(df_f, llm_judge, "Radar – LLM-Judge Metrics"),
                    use_container_width=True,
                    key="gen_llm_radar",
                )

            if string_m:
                st.subheader("String / N-gram Overlap Metrics")
                st.plotly_chart(
                    create_box_by_type(df_f, string_m, "String Similarity Distributions"),
                    use_container_width=True,
                    key="gen_string_box",
                )

            # Individual bars
            st.subheader("Per-Metric Breakdown")
            cols = st.columns(3)
            for i, m in enumerate(gen_m):
                with cols[i % 3]:
                    st.plotly_chart(
                        create_bar_by_type(df_f, m, GENERATION_METRICS.get(m, m)),
                        use_container_width=True,
                        key=f"gen_bar_{m}",
                    )

    # ------------------------------------------------------------------
    # End-to-end
    # ------------------------------------------------------------------
    with tab_e2e:
        st.header("End-to-End Failure Modes")
        st.markdown(
            """
            | Metric | What a low / high score indicates |
            |--------|-----------------------------------|
            | **Noise sensitivity** | High → system is strongly affected by noisy/irrelevant context |
            | **Response relevancy** | Low → answer is not relevant to the question |
            | **Semantic / String similarity** | Low → answer diverges from reference meaning |
            """
        )

        if not e2e_m:
            st.warning("No end-to-end metrics found in the CSV.")
        else:
            st.subheader("Overall Mean / Median")
            st.dataframe(overall_mean_median(df_f, e2e_m), use_container_width=True, hide_index=True)
            st.subheader("Mean / Median by Question Type")
            st.dataframe(mean_median_table(df_f, e2e_m), use_container_width=True, hide_index=True)

            st.plotly_chart(
                create_heatmap(df_f, e2e_m, "Mean End-to-End Scores by Type × Metric"),
                use_container_width=True,
                key="e2e_heatmap",
            )
            st.plotly_chart(
                create_box_by_type(df_f, e2e_m, "End-to-End Metric Distributions"),
                use_container_width=True,
                key="e2e_box",
            )
            st.plotly_chart(
                create_radar(df_f, e2e_m, "Radar – End-to-End Metrics"),
                use_container_width=True,
                key="e2e_radar",
            )

            cols = st.columns(3)
            for i, m in enumerate(e2e_m):
                with cols[i % 3]:
                    st.plotly_chart(
                        create_bar_by_type(df_f, m, END_TO_END_METRICS.get(m, m)),
                        use_container_width=True,
                        key=f"e2e_bar_{m}",
                    )

    # ------------------------------------------------------------------
    # Generation cost / latency
    # ------------------------------------------------------------------
    with tab_gen_cost:
        st.header("Generation Cost & Latency")

        cost_cols = [
            c
            for c in [
                "input_token_count",
                "output_token_count",
                "generation_input_tokens",
                "generation_output_tokens",
                "generation_latency_s",
                "generation_llm_calls",
                "elapsed_time",
            ]
            if c in df_f.columns
        ]
        tool_like = [c for c in df_f.columns if "tool" in c.lower() and "call" in c.lower()]
        cost_cols = list(dict.fromkeys(cost_cols + tool_like))

        if cost_cols:
            st.subheader("Overall Mean / Median")
            st.dataframe(overall_mean_median(df_f, cost_cols), use_container_width=True, hide_index=True)

            st.subheader("Mean / Median by Question Type")
            st.dataframe(mean_median_table(df_f, cost_cols), use_container_width=True, hide_index=True)

            st.subheader("Distributions (histograms)")
            hist_candidates = [
                c
                for c in [
                    "input_token_count",
                    "output_token_count",
                    "generation_input_tokens",
                    "generation_output_tokens",
                    "generation_llm_calls",
                    "generation_latency_s",
                    "elapsed_time",
                ]
                + tool_like
                if c in df_f.columns
            ]
            if hist_candidates:
                n_cols = min(3, len(hist_candidates))
                cols = st.columns(n_cols)
                for i, m in enumerate(hist_candidates):
                    with cols[i % n_cols]:
                        st.plotly_chart(
                            create_histogram(df_f, m, f"{m.replace('_', ' ').title()}"),
                            use_container_width=True,
                            key=f"cost_hist_{m}",
                        )

            c1, c2 = st.columns(2)
            with c1:
                if "generation_latency_s" in df_f:
                    st.plotly_chart(
                        create_bar_by_type(df_f, "generation_latency_s", "Mean Generation Latency (s)"),
                        use_container_width=True,
                        key="cost_latency_bar",
                    )
            with c2:
                if "generation_input_tokens" in df_f:
                    st.plotly_chart(
                        create_bar_by_type(
                            df_f, "generation_input_tokens", "Mean Generation Input Tokens"
                        ),
                        use_container_width=True,
                        key="cost_tokens_bar",
                    )

            if {"generation_input_tokens", "generation_latency_s"}.issubset(df_f.columns):
                fig_sc = px.scatter(
                    df_f,
                    x="generation_input_tokens",
                    y="generation_latency_s",
                    color="type",
                    size="generation_llm_calls" if "generation_llm_calls" in df_f else None,
                    hover_data=["question"] if "question" in df_f else None,
                    title="Latency vs Generation Input Tokens (size = # LLM calls)",
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig_sc.update_layout(height=450)
                st.plotly_chart(fig_sc, use_container_width=True, key="cost_scatter")
        else:
            st.info("No cost / latency columns found.")

    with tab_agent:
        st.header("Agent related metrics")
        agent_cols = agent_metric_columns(df_f)
        if not agent_cols:
            st.info("No agent latency / LLM-call / token columns found in this CSV.")
        else:
            st.subheader("Overall mean / median")
            overall_rows = []
            for label, col in agent_cols.items():
                s = df_f[col].dropna()
                if s.empty:
                    continue
                overall_rows.append(
                    {
                        "metric": label,
                        "column": col,
                        "mean": float(s.mean()),
                        "median": float(s.median()),
                        "n": int(s.count()),
                    }
                )
            if overall_rows:
                odf = pd.DataFrame(overall_rows)
                st.dataframe(
                    odf.style.format({"mean": "{:.2f}", "median": "{:.2f}"}),
                    use_container_width=True,
                    hide_index=True,
                )
            st.subheader("Mean / median by question type")
            present = list(agent_cols.values())
            by_type = mean_median_table(df_f, present)
            if not by_type.empty:
                st.dataframe(by_type, use_container_width=True, hide_index=True)
            for label, col in agent_cols.items():
                c1, c2 = st.columns(2)
                with c1:
                    st.plotly_chart(
                        create_histogram(df_f, col, f"Distribution of {label}"),
                        use_container_width=True,
                        key=f"agent_hist_{col}",
                    )
                with c2:
                    st.plotly_chart(
                        create_bar_by_type(df_f, col, f"Mean {label} by type"),
                        use_container_width=True,
                        key=f"agent_bar_{col}",
                    )

    with tab_eval:
        st.header("Evaluation metrics")
        metric_lat = metric_latency_ms(df_f)
        if metric_lat is not None:
            st.subheader("Metric / evaluation latency (per-row total, ms)")
            s_lat = metric_lat.dropna()
            if not s_lat.empty:
                st.write(
                    f"Mean: **{s_lat.mean():,.1f} ms**  ·  Median: **{s_lat.median():,.1f} ms**"
                )
                lat_df = df_f.assign(metric_latency_ms=metric_lat)
                st.dataframe(
                    mean_median_table(lat_df, ["metric_latency_ms"]),
                    use_container_width=True,
                    hide_index=True,
                )
                st.plotly_chart(
                    create_bar_by_type(
                        lat_df, "metric_latency_ms", "Mean metric latency (ms) by type"
                    ),
                    use_container_width=True,
                    key="eval_lat_bar",
                )
        else:
            st.info("No per-metric latency columns (*_latency_ms) found.")
        chunk_col = _resolve_col(df_f, "chunk_length", "n_contexts")
        if chunk_col:
            st.subheader("Retrieved chunks")
            s = df_f[chunk_col].dropna()
            if not s.empty:
                st.write(
                    f"Mean: **{s.mean():,.2f}**  ·  Median: **{s.median():,.2f}**"
                )
                st.dataframe(
                    mean_median_table(df_f, [chunk_col]),
                    use_container_width=True,
                    hide_index=True,
                )
                st.plotly_chart(
                    create_bar_by_type(df_f, chunk_col, f"Mean {chunk_col} by type"),
                    use_container_width=True,
                    key="eval_chunk_bar",
                )
        st.subheader("Score metrics (overall mean / median)")
        score_vars = [m["variable"] for m in EVALUATION_METRICS_CATALOG if m["variable"] in df_f.columns]
        overall = overall_mean_median(df_f, score_vars)
        if not overall.empty:
            name_map = {m["variable"]: m["name"] for m in EVALUATION_METRICS_CATALOG}
            overall["metric"] = overall["metric"].map(lambda x: name_map.get(x, x))
            st.dataframe(overall, use_container_width=True, hide_index=True)
        else:
            st.info("No evaluation score columns found.")
        st.subheader("Score metrics by question type")
        if score_vars:
            st.dataframe(
                mean_median_table(df_f, score_vars),
                use_container_width=True,
                hide_index=True,
            )

    with tab_moe:
        st.header("Margin of Error")
        conf = st.select_slider(
            "Confidence level",
            options=[0.80, 0.90, 0.95, 0.98, 0.99],
            value=0.99,
            format_func=lambda x: f"{x * 100:.0f}%",
            key="moe_conf_posthoc",
            help="Uses the sample standard deviation of each metric (notebook formula). "
                 "Falls back to conservative σ=0.5 when a metric has zero variance.",
        )
        st.caption(
            "MoE = z · σ / √n  where σ is the observed sample std of the metric "
            "(pandas skips NaNs). n is the number of non-null rows."
        )
        rows = []
        for m in EVALUATION_METRICS_CATALOG:
            col = m["variable"]
            if col not in df_f.columns:
                continue
            series = df_f[col]
            n_valid = int(series.notna().sum())
            if n_valid == 0:
                rows.append(
                    {
                        "metric": m["name"],
                        "column": col,
                        "std": None,
                        "n": 0,
                        "MoE": None,
                    }
                )
                continue
            metric_std = float(series.std())
            if np.isnan(metric_std) or metric_std == 0:
                metric_std = 0.5
            moe = margin_of_error(n=n_valid, confidence=conf, std=metric_std)
            rows.append(
                {
                    "metric": m["name"],
                    "column": col,
                    "std": round(metric_std, 4),
                    "n": n_valid,
                    "MoE": round(moe, 4),
                }
            )
        if rows:
            moe_df = pd.DataFrame(rows)
            st.dataframe(
                moe_df.style.format(
                    {"std": "{:.4f}", "MoE": "±{:.4f}"},
                    na_rep="—",
                ),
                use_container_width=True,
                hide_index=True,
            )
            plot_df = moe_df.dropna(subset=["MoE"])
            if not plot_df.empty:
                fig = px.bar(
                    plot_df,
                    x="metric",
                    y="MoE",
                    title=f"Margin of error at {conf * 100:.0f}% confidence",
                    color="MoE",
                    color_continuous_scale="Blues",
                )
                fig.update_layout(xaxis_tickangle=-35, height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True, key="moe_bar")
        else:
            st.info("No evaluation metrics available for MoE calculation.")

    # ------------------------------------------------------------------
    # Data explorer
    # ------------------------------------------------------------------
    with tab_explorer:
        st.header("Data Explorer")

        display_cols = [
            c
            for c in [
                "type",
                "source",
                "chapter",
                "question",
                "generation_answer",
                "answer",
                "input_token_count",
                "output_token_count",
                "generation_latency_s",
                "generation_llm_calls",
                "context_precision",
                "context_recall",
                "context_entities_recall",
                "context_relevance",
                "faithfulness",
                "response_groundedness",
                "answer_accuracy",
                "factual_correctness",
                "metric_bleu",
                "metric_chrf",
                "metric_rouge_l",
                "noise_sensitivity",
                "response_relevancy",
                "nonllm_string_similarity",
            ]
            if c in df_f.columns
        ]

        st.dataframe(
            df_f[display_cols].reset_index(drop=True),
            use_container_width=True,
            height=480,
        )

        if show_raw:
            st.subheader("Full table")
            st.dataframe(df_f, use_container_width=True)

    st.markdown("---")
    st.caption(
        "Health scores = unweighted mean of available metrics in each category "
        "(noise_sensitivity is inverted). Data source: unified FAISS evaluation CSV."
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="RAG Evaluation Metrics Dashboard",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  streamlit run metric_visualizer.py -- --csv path/to/eval.csv\n"
            "  python metric_visualizer.py --csv path/to/eval.csv\n"
        ),
    )
    parser.add_argument(
        "--csv",
        "-c",
        dest="csv_path",
        type=str,
        default=None,
        help="Path to the evaluation CSV file",
    )
    # When launched via `streamlit run ... -- --csv ...`, Streamlit leaves the
    # extra args in sys.argv; argparse will pick them up.
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(csv_path=args.csv_path)
