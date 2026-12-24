"""Post-run analysis tabs.

Seven tabs, rendered once a run has finished:

1. Overview          – run funnel, health score, pass rate (Wilson CI) and a
                       mean ± CI chart per metric with Δ vs the previous run.
2. Retrieval         – rank of the first relevant chunk, hit@k, miss rate by
                       chapter / source, context precision vs recall, n_contexts.
3. Generation        – faithfulness vs correctness quadrants, attribution,
                       score distributions and abstention.
4. Failure modes     – target status per question type (runs with a target per type),
                       metric × mode heatmap with n per cell, pass rate by mode.
5. Latency & cost    – stage percentiles, agent latency by mode and vs context
                       size, judge cost per metric, cost per (passing) question.
6. Metric diagnostics– Spearman correlation, missing / error rate, convergence,
                       observed MoE and bootstrap CIs for ranking metrics.
7. Drill-down        – worst questions with full text and per-chunk relevance.

The ``compute_*`` functions are pure (pandas in, pandas out) so they can be
unit-tested without Streamlit; the ``render_*`` functions draw them.
"""

from __future__ import annotations

import ast
import html
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.data_prep import chunk_to_text, parse_generation_chunks
from ui.common import (
    END_TO_END_METRICS,
    GENERATION_METRICS,
    INVERT_FOR_HEALTH,
    RETRIEVAL_METRICS,
    _z,
    health_color,
    health_score,
)
from ui.evaluator.constants import FAILURE_MODES, PER_QUESTION_RANKING
from ui.evaluator.helpers import chunk_relevance_flags
from ui.evaluator.live_panels import (
    FAITHFULNESS_METRICS,
    NEGATIVE_MODE,
    DashboardSettings,
    _first_available,
    _label,
    _num,
    _successful,
    _truncate,
    compute_abstention,
    compute_cost,
    compute_metric_failure_rates,
    compute_metric_summary,
    compute_token_usage,
    pass_metric,
    render_attribution,
    render_convergence,
    score_metrics,
    type_weighted_mean,
)
from ui.evaluator.theme import colorway, latency_colors, palette, style_fig

#: Cells of the failure-mode heatmap with fewer questions than this are greyed out.
LOW_N = 5
#: Correctness metrics for the generation quadrant chart, in order of preference.
QUADRANT_CORRECTNESS = ("answer_accuracy", "factual_correctness", "nonllm_string_similarity")
ALL_SCORE_METRICS = (
    list(RETRIEVAL_METRICS)
    + list(GENERATION_METRICS)
    + list(END_TO_END_METRICS)
    + sorted(PER_QUESTION_RANKING)
)
GENERATION_DIST_METRICS = list(GENERATION_METRICS) + list(END_TO_END_METRICS)
TIMING_STAGES = [
    ("question_gen_s", "Question generation"),
    ("agent_s", "Agent response"),
    ("evaluation_s", "Evaluation"),
]


@dataclass
class RunContext:
    """Everything the tabs need besides the results frame. All optional, so the
    tabs also work on a results CSV loaded from disk."""

    selected: Optional[List[str]] = None
    confidence: float = 0.95
    settings: DashboardSettings = field(default_factory=DashboardSettings)
    modes: List[str] = field(default_factory=lambda: list(FAILURE_MODES))
    attempted: Optional[int] = None
    skip_log: List[Dict[str, Any]] = field(default_factory=list)
    timings: Optional[pd.DataFrame] = None
    gen_usage: Optional[List[Dict[str, float]]] = None
    baseline: Optional[pd.DataFrame] = None
    relevance_threshold: float = 0.25
    # ``PlanTracker.metric_status``; set only when the target applied to each question type
    target_status: Optional[pd.DataFrame] = None

    @property
    def weight_by_type(self) -> bool:
        """Types have different sizes by design, so overall scores average the type means."""
        return self.target_status is not None


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Wilson score interval for a proportion; (nan, nan) when n == 0."""
    if n <= 0:
        return float("nan"), float("nan")
    z = _z(confidence)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_ci(
    values: pd.Series, confidence: float = 0.95, n_boot: int = 2000, seed: int = 0
) -> Tuple[float, float]:
    """Percentile bootstrap CI of the mean; (nan, nan) with fewer than 2 values."""
    v = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    alpha = (1 - confidence) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def infer_selected(df: pd.DataFrame) -> List[str]:
    """Score metrics present in ``df`` (used when the selection is unknown)."""
    return [m for m in ALL_SCORE_METRICS if m in df.columns and _num(df, m).notna().any()]


def compute_funnel(df: pd.DataFrame, selected: Sequence[str], attempted: Optional[int], n_skipped: int) -> Dict[str, int]:
    """Attempted → recorded → agent succeeded → scored (≥1 selected metric)."""
    recorded = len(df)
    ok = _successful(df)
    metrics = score_metrics(df, selected)
    if metrics:
        scored = int(df.loc[ok, metrics].apply(pd.to_numeric, errors="coerce").notna().any(axis=1).sum())
    else:
        scored = 0
    return {
        "Attempted": int(attempted) if attempted is not None else recorded + n_skipped,
        "Recorded": recorded,
        "Agent succeeded": int(ok.sum()),
        "Scored": scored,
    }


def compute_rank_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Count per first-relevant rank (1, 2, …) plus a ``miss`` row for rank 0."""
    if "first_relevant_rank" not in df.columns:
        return pd.DataFrame(columns=["rank", "count"])
    r = _num(df, "first_relevant_rank").dropna().astype(int)
    if r.empty:
        return pd.DataFrame(columns=["rank", "count"])
    counts = r[r > 0].value_counts().sort_index()
    rows = [{"rank": str(k), "count": int(v)} for k, v in counts.items()]
    rows.append({"rank": "miss", "count": int((r == 0).sum())})
    return pd.DataFrame(rows)


def compute_hit_at_k(df: pd.DataFrame, k_values: Sequence[int] = (1, 3, 5, 10)) -> Dict[int, float]:
    """Share of ranked questions whose first relevant chunk is within the top k."""
    if "first_relevant_rank" not in df.columns:
        return {}
    r = _num(df, "first_relevant_rank").dropna()
    if r.empty:
        return {}
    return {k: float(((r >= 1) & (r <= k)).mean()) for k in k_values}


def compute_miss_rate_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Retrieval miss rate (first relevant rank = 0) per value of ``col``."""
    if col not in df.columns or "first_relevant_rank" not in df.columns:
        return pd.DataFrame(columns=[col, "n", "misses", "miss_rate"])
    r = _num(df, "first_relevant_rank")
    frame = pd.DataFrame({col: df[col].astype(str), "rank": r}).dropna(subset=["rank"])
    if frame.empty:
        return pd.DataFrame(columns=[col, "n", "misses", "miss_rate"])
    g = frame.groupby(col)["rank"]
    out = pd.DataFrame({"n": g.size(), "misses": g.apply(lambda s: int((s == 0).sum()))})
    out["miss_rate"] = out["misses"] / out["n"]
    return out.reset_index().sort_values(["miss_rate", "n"], ascending=[False, False])


def compute_score_by_mode_n(
    df: pd.DataFrame, metrics: Sequence[str], modes: Sequence[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and n per metric (rows) × failure mode (columns)."""
    if df.empty or "type" not in df.columns or not metrics:
        return pd.DataFrame(), pd.DataFrame()
    frame = pd.DataFrame({m: _num(df, m) for m in metrics})
    frame["type"] = df["type"].values
    g = frame.groupby("type")[list(metrics)]
    means, counts = g.mean(), g.count()
    order = [m for m in modes if m in means.index] + [m for m in means.index if m not in modes]
    return means.reindex(order).T, counts.reindex(order).T


def compute_pass_by_mode(
    df: pd.DataFrame, metric: str, threshold: float, confidence: float
) -> pd.DataFrame:
    """Pass rate with Wilson CI per failure mode, worst first."""
    if "type" not in df.columns:
        return pd.DataFrame()
    vals = _num(df, metric)
    rows = []
    for mode, idx in df.groupby("type").groups.items():
        v = vals.loc[idx].dropna()
        if v.empty:
            continue
        k = int((v >= threshold).sum())
        lo, hi = wilson_interval(k, len(v), confidence)
        rows.append({"type": mode, "n": len(v), "passed": k, "rate": k / len(v), "low": lo, "high": hi})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("rate")


def compute_latency_percentiles(timings: pd.DataFrame) -> pd.DataFrame:
    """p50 / p90 / p95 / max seconds per pipeline stage."""
    rows = []
    for col, name in TIMING_STAGES:
        if timings is None or col not in timings.columns:
            continue
        s = pd.to_numeric(timings[col], errors="coerce").dropna()
        if s.empty:
            continue
        rows.append(
            {
                "stage": name,
                "n": int(s.count()),
                "mean": float(s.mean()),
                "p50": float(s.quantile(0.5)),
                "p90": float(s.quantile(0.9)),
                "p95": float(s.quantile(0.95)),
                "max": float(s.max()),
            }
        )
    return pd.DataFrame(rows)


def compute_metric_cost(df: pd.DataFrame, metrics: Sequence[str]) -> pd.DataFrame:
    """Mean judge latency and tokens per question, per metric."""
    rows = []
    for m in metrics:
        lat = _num(df, f"{m}_latency_ms")
        tin = _num(df, f"{m}_input_tokens")
        tout = _num(df, f"{m}_output_tokens")
        if lat.notna().sum() == 0 and tin.notna().sum() == 0:
            continue
        rows.append(
            {
                "metric": m,
                "label": _label(m),
                "latency_ms": float(lat.mean()) if lat.notna().any() else float("nan"),
                "tokens": float((tin.fillna(0) + tout.fillna(0)).mean()),
            }
        )
    return pd.DataFrame(rows)


def compute_metric_correlation(df: pd.DataFrame, metrics: Sequence[str], min_pairs: int = 5) -> pd.DataFrame:
    """Spearman correlation between metrics (pairs with < ``min_pairs`` rows → NaN)."""
    if len(metrics) < 2:
        return pd.DataFrame()
    frame = pd.DataFrame({m: _num(df, m) for m in metrics})
    frame = frame.loc[:, frame.nunique(dropna=True) > 1]
    if frame.shape[1] < 2:
        return pd.DataFrame()
    return frame.corr(method="spearman", min_periods=min_pairs)


def _parse_list(value: Any) -> List[Any]:
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            parsed = ast.literal_eval(value)
            return list(parsed) if isinstance(parsed, (list, tuple)) else []
        except (ValueError, SyntaxError):
            return []
    return []


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def _plot(fig: go.Figure, key: str) -> None:
    style_fig(fig)
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


def _direction(metric: str) -> str:
    return "↓ lower is better" if metric in INVERT_FOR_HEALTH else "↑ higher is better"


# ---------------------------------------------------------------------------
# 1. Overview
# ---------------------------------------------------------------------------
def _render_overview(df: pd.DataFrame, ctx: RunContext, selected: List[str]) -> None:
    funnel = compute_funnel(df, selected, ctx.attempted, len(ctx.skip_log))
    st.subheader("Run funnel")
    cols = st.columns(len(funnel))
    for col, (name, value) in zip(cols, funnel.items()):
        col.metric(name, value)
    if ctx.skip_log:
        skips = pd.DataFrame(ctx.skip_log)
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Skipped by reason")
            st.dataframe(
                skips.groupby("reason").size().rename("count").sort_values(ascending=False).reset_index(),
                width="stretch", hide_index=True,
            )
        with c2:
            st.caption("Skipped by failure mode")
            st.dataframe(
                skips.groupby("type").size().rename("count").sort_values(ascending=False).reset_index(),
                width="stretch", hide_index=True,
            )

    metrics = score_metrics(df, selected)
    c1, c2 = st.columns(2)
    if ctx.weight_by_type:
        hs = health_score(pd.DataFrame([{m: type_weighted_mean(df, m)[0] for m in metrics}]), metrics)
    else:
        hs = health_score(df.assign(**{m: _num(df, m) for m in metrics}), metrics)
    c1.markdown(
        f"<div style='font-size:0.9rem;color:{palette()['muted']}'>Health score</div>"
        f"<div style='font-size:2.2rem;font-weight:700;color:{health_color(hs)}'>"
        f"{'—' if np.isnan(hs) else f'{hs:.3f}'}</div>",
        unsafe_allow_html=True,
    )
    c1.caption("Mean of the selected metrics (lower-is-better metrics inverted).")
    pm = pass_metric(df, selected)
    if pm:
        v = _num(df, pm).dropna()
        k = int((v >= ctx.settings.pass_threshold).sum())
        lo, hi = wilson_interval(k, len(v), ctx.confidence)
        by_mode = (
            compute_pass_by_mode(df, pm, ctx.settings.pass_threshold, ctx.confidence)
            if ctx.weight_by_type
            else pd.DataFrame()
        )
        if not by_mode.empty:
            c2.metric("Pass rate", f"{by_mode['rate'].mean() * 100:.0f}%")
            c2.caption(
                f"{_label(pm)} ≥ {ctx.settings.pass_threshold:g} · n={len(v)} · "
                "average of the pass rates per question type"
            )
        else:
            c2.metric("Pass rate", f"{k / len(v) * 100:.0f}%" if len(v) else "—")
        if len(v) and by_mode.empty:
            c2.caption(
                f"{_label(pm)} ≥ {ctx.settings.pass_threshold:g} · n={len(v)} · "
                f"{ctx.confidence * 100:.0f}% Wilson CI {lo * 100:.0f}–{hi * 100:.0f}%"
            )

    summary = compute_metric_summary(
        df, metrics, ctx.confidence, None, ctx.baseline, weight_by_type=ctx.weight_by_type
    )
    if summary.empty:
        return
    st.subheader("Metric means")
    st.caption(
        f"Mean with {ctx.confidence * 100:.0f}% confidence interval (observed σ). "
        "◇ marks the previous run stored in the output file, when there is one."
        + (" Every question type counts equally: scores are the average of the type means."
           if ctx.weight_by_type else "")
    )
    summary = summary.iloc[::-1]
    labels = [f"{r.label} {'↓' if r.lower_is_better else '↑'}" for r in summary.itertuples()]
    p = palette()
    err_plus = (summary["ci_high"] - summary["mean"]).fillna(0)
    err_minus = (summary["mean"] - summary["ci_low"]).fillna(0)
    fig = go.Figure(
        go.Scatter(
            x=summary["mean"],
            y=labels,
            mode="markers",
            marker=dict(size=10, color=p["accent"]),
            error_x=dict(type="data", symmetric=False, array=err_plus, arrayminus=err_minus, color=p["accent"], thickness=2),
            customdata=np.stack([summary["n"], summary["ci_low"], summary["ci_high"]], axis=-1),
            hovertemplate="%{y}<br>mean %{x:.3f}<br>CI %{customdata[1]:.3f}–%{customdata[2]:.3f}<br>n=%{customdata[0]}<extra></extra>",
            name="this run",
        )
    )
    base = summary["baseline_mean"]
    if base.notna().any():
        fig.add_trace(
            go.Scatter(
                x=base, y=labels, mode="markers", name="previous run",
                marker=dict(symbol="diamond-open", size=11, color=p["amber"], line=dict(width=2)),
                hovertemplate="%{y}<br>previous %{x:.3f}<extra></extra>",
            )
        )
    fig.update_layout(
        height=max(240, 34 * len(summary) + 100),
        xaxis_title="Score",
        margin=dict(t=30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(range=[-0.02, 1.02])
    fig.update_yaxes(automargin=True)
    _plot(fig, "post_overview_forest")


# ---------------------------------------------------------------------------
# 2. Retrieval
# ---------------------------------------------------------------------------
def _render_retrieval(df: pd.DataFrame, ctx: RunContext) -> None:
    p = palette()
    dist = compute_rank_distribution(df)
    if dist.empty:
        st.info(
            "No first-relevant-rank data: this column is recorded for answerable questions "
            "where the agent returned chunks."
        )
    else:
        st.subheader("Rank of the first relevant chunk")
        st.caption(
            "Relevance is the token-overlap heuristic against the gold chunks "
            f"(threshold {ctx.relevance_threshold:g}). Unsupported questions are excluded."
        )
        colors = [p["amber"] if r == "miss" else p["accent_fill"] for r in dist["rank"]]
        fig = go.Figure(
            go.Bar(x=dist["rank"], y=dist["count"], marker=dict(color=colors),
                   text=dist["count"], textposition="outside", cliponaxis=False)
        )
        fig.update_layout(height=320, xaxis_title="Rank", yaxis_title="Questions", margin=dict(t=30, b=40), bargap=0.35)
        fig.update_xaxes(type="category")
        _plot(fig, "post_rank_dist")

        hits = compute_hit_at_k(df)
        n_ranked = int(_num(df, "first_relevant_rank").notna().sum())
        cols = st.columns(len(hits) + 1)
        for col, (k, v) in zip(cols, hits.items()):
            col.metric(f"Hit@{k}", f"{v * 100:.0f}%")
        r = _num(df, "first_relevant_rank").dropna()
        cols[-1].metric("Miss rate", f"{(r == 0).mean() * 100:.0f}%", help="No relevant chunk anywhere in the retrieved list.")
        st.caption(f"n={n_ranked} answerable questions with retrieved chunks.")

        for col_name, title in (("chapter", "chapter"), ("source", "source")):
            mr = compute_miss_rate_by(df, col_name)
            if mr.empty or mr[col_name].nunique() < 2:
                continue
            top = mr.head(15).iloc[::-1]
            st.subheader(f"Retrieval miss rate by {title}")
            st.caption(f"Worst {len(top)} {title}s; n is the number of questions drawn from each.")
            fig = go.Figure(
                go.Bar(
                    x=top["miss_rate"] * 100,
                    y=[_truncate(v, 50) for v in top[col_name]],
                    orientation="h",
                    marker=dict(color=p["amber"]),
                    text=[f"{m}/{n}" for m, n in zip(top["misses"], top["n"])],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{y}<br>miss rate %{x:.0f}%<extra></extra>",
                )
            )
            fig.update_layout(height=max(220, 28 * len(top) + 80), xaxis_title="Miss rate (%)", margin=dict(t=20, b=40))
            fig.update_xaxes(range=[0, 115])
            fig.update_yaxes(automargin=True)
            _plot(fig, f"post_miss_{col_name}")

    if all(c in df.columns and _num(df, c).notna().any() for c in ("context_precision", "context_recall")):
        st.subheader("Context precision vs recall")
        _mode_scatter(df, "context_precision", "context_recall", "post_ctx_pr")

    if "n_contexts" in df.columns and _num(df, "n_contexts").notna().any():
        st.subheader("Number of retrieved contexts")
        nc = _num(df, "n_contexts").dropna()
        st.caption(f"mean {nc.mean():.2f} · median {nc.median():.0f} · max {nc.max():.0f}")
        fig = go.Figure(go.Histogram(x=nc, marker=dict(color=p["accent_fill"])))
        fig.update_layout(height=280, xaxis_title="n_contexts", yaxis_title="Questions", margin=dict(t=20, b=40), bargap=0.1)
        _plot(fig, "post_n_contexts")


def _mode_scatter(
    df: pd.DataFrame, x: str, y: str, key: str, threshold: Optional[float] = None
) -> None:
    colors = colorway()
    types = df["type"].astype(str) if "type" in df.columns else pd.Series("all", index=df.index)
    fig = go.Figure()
    for i, mode in enumerate(pd.unique(types)):
        mask = (types == mode) & _num(df, x).notna() & _num(df, y).notna()
        if not mask.any():
            continue
        fig.add_trace(
            go.Scatter(
                x=_num(df, x)[mask],
                y=_num(df, y)[mask],
                mode="markers",
                name=mode,
                marker=dict(size=9, color=colors[i % len(colors)], opacity=0.8),
                customdata=[[q] for q in df.loc[mask, "question"].map(lambda t: _truncate(t, 90))]
                if "question" in df.columns else None,
                hovertemplate=(f"{_label(x)} %{{x:.2f}}<br>{_label(y)} %{{y:.2f}}"
                               + ("<br>%{customdata[0]}" if "question" in df.columns else "")
                               + "<extra>" + mode + "</extra>"),
            )
        )
    if threshold is not None:
        p = palette()
        for fn in (fig.add_vline, fig.add_hline):
            fn(threshold, line=dict(color=p["muted"], dash="dot", width=1))
    fig.update_layout(
        height=420,
        xaxis_title=_label(x),
        yaxis_title=_label(y),
        margin=dict(t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(range=[-0.05, 1.05])
    fig.update_yaxes(range=[-0.05, 1.05])
    _plot(fig, key)


# ---------------------------------------------------------------------------
# 3. Generation
# ---------------------------------------------------------------------------
def _render_generation(df: pd.DataFrame, ctx: RunContext, selected: List[str]) -> None:
    thr = ctx.settings.signal_threshold
    faith = _first_available(df, FAITHFULNESS_METRICS)
    corr = _first_available(df, QUADRANT_CORRECTNESS)
    answerable = df[df["type"] != NEGATIVE_MODE] if "type" in df.columns else df
    if faith and corr and not answerable.empty:
        st.subheader("Grounding vs correctness")
        st.caption(
            f"Answerable questions. Dotted lines at the attribution threshold ({thr:g}). "
            "Top right: grounded and correct · bottom right: grounded but wrong "
            "(usually retrieval) · top left: correct but not grounded (answered from "
            "the model's own knowledge) · bottom left: hallucination."
        )
        _mode_scatter(answerable, faith, corr, "post_quadrant", threshold=thr)
        x, y = _num(answerable, faith), _num(answerable, corr)
        both = x.notna() & y.notna()
        if both.any():
            quad = {
                "Grounded & correct": ((x >= thr) & (y >= thr) & both).sum(),
                "Grounded, wrong": ((x >= thr) & (y < thr) & both).sum(),
                "Correct, not grounded": ((x < thr) & (y >= thr) & both).sum(),
                "Hallucination": ((x < thr) & (y < thr) & both).sum(),
            }
            cols = st.columns(4)
            for col, (name, cnt) in zip(cols, quad.items()):
                col.metric(name, f"{cnt / both.sum() * 100:.0f}%", help=f"{int(cnt)} of {int(both.sum())}")

    render_attribution(df, ctx.modes, thr, key_prefix="post_attr")

    dist_metrics = [m for m in score_metrics(df, selected) if m in GENERATION_DIST_METRICS]
    if dist_metrics:
        st.subheader("Score distributions")
        st.caption("Each dot is one question. LLM-judge scores are often bimodal, which a mean hides.")
        colors = colorway()
        fig = go.Figure()
        for i, m in enumerate(dist_metrics):
            fig.add_trace(
                go.Box(
                    y=_num(df, m).dropna(),
                    name=f"{_label(m)} {'↓' if m in INVERT_FOR_HEALTH else '↑'}",
                    boxpoints="all",
                    jitter=0.4,
                    pointpos=0,
                    marker=dict(size=5, color=colors[i % len(colors)], opacity=0.6),
                    line=dict(color=colors[i % len(colors)]),
                    fillcolor="rgba(0,0,0,0)",
                )
            )
        fig.update_layout(height=400, showlegend=False, yaxis_title="Score", margin=dict(t=20, b=40))
        fig.update_yaxes(range=[-0.05, 1.05])
        fig.update_xaxes(tickangle=-30, automargin=True)
        _plot(fig, "post_gen_dist")

    ab = compute_abstention(df)
    if ab["negative_n"] or ab["other_n"]:
        st.subheader("Abstention")
        c1, c2 = st.columns(2)
        for col, key, n_key, title, note in (
            (c1, "negative_rate", "negative_n", "Abstention on unsupported questions", "higher is better"),
            (c2, "other_rate", "other_n", "False abstention on answerable questions", "lower is better"),
        ):
            rate, n = ab[key], ab[n_key]
            col.metric(title, "—" if np.isnan(rate) else f"{rate * 100:.0f}%")
            if n:
                lo, hi = wilson_interval(int(round(rate * n)), n, ctx.confidence)
                col.caption(f"n={n} · {note} · CI {lo * 100:.0f}–{hi * 100:.0f}%")


# ---------------------------------------------------------------------------
# 4. Failure modes
# ---------------------------------------------------------------------------
def _render_target_status(status: pd.DataFrame) -> None:
    """Target per question type and controlled metric, and a check of the σ used."""
    st.subheader("Target status per question type")
    st.dataframe(
        pd.DataFrame(
            {
                "Question type": status["type"],
                "Metric": [_label(m) for m in status["metric"]],
                "Mean": status["mean"],
                "MoE (±)": status["moe"],
                "n": status["n"],
                "Needed": status["needed"],
                "Target met": status["met"],
                "σ used": status["sigma"],
                "σ from": status["source"],
                "σ in this run (upper limit)": status["observed_upper"],
            }
        ).round(4),
        width="stretch", hide_index=True,
    )
    st.caption(
        "The MoE uses the σ that set the sample size, including the Bonferroni correction when "
        "all metrics had to meet the target together. The last column is the upper limit of the "
        "95% bootstrap interval of σ over all questions of this run."
    )
    if not status["met"].all():
        st.warning(
            "The target was not met for: "
            + ", ".join(dict.fromkeys(status.loc[~status["met"], "type"]))
            + ". These types reached their attempt limit first."
        )
    high = status[status["met"] & ~status["holds"]]
    if not high.empty:
        st.warning(
            "σ in this run is higher than expected, so the real margin of error may be wider than the target for: "
            + "; ".join(f"{r.type} – {_label(r.metric)}" for r in high.itertuples())
            + "."
        )


def _render_failure_modes(df: pd.DataFrame, ctx: RunContext, selected: List[str]) -> None:
    if ctx.target_status is not None and not ctx.target_status.empty:
        _render_target_status(ctx.target_status)
    metrics = score_metrics(df, selected)
    means, counts = compute_score_by_mode_n(df, metrics, ctx.modes)
    p = palette()
    if not means.empty:
        st.subheader("Mean score by failure mode")
        st.caption(f"Cell text: mean and n. Cells with n < {LOW_N} are greyed out (too few questions to trust).")
        z = means.values.astype(float)
        n = counts.values
        z_show = np.where(n >= LOW_N, z, np.nan)
        text = [
            ["" if np.isnan(v) else f"{v:.2f}<br>n={int(c)}" for v, c in zip(rz, rn)]
            for rz, rn in zip(z, n)
        ]
        ylabels = [f"{_label(m)} {'↓' if m in INVERT_FOR_HEALTH else '↑'}" for m in means.index]
        fig = go.Figure()
        fig.add_trace(
            go.Heatmap(
                z=np.where(np.isnan(z), np.nan, 0.0), x=list(means.columns), y=ylabels,
                colorscale=[[0, p["border"]], [1, p["border"]]], showscale=False, hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Heatmap(
                z=z_show, x=list(means.columns), y=ylabels, text=text, texttemplate="%{text}",
                colorscale=[[0.0, p["amber"]], [0.5, p["inner"]], [1.0, p["accent"]]],
                zmin=0, zmax=1, colorbar=dict(title="mean", thickness=12),
                hovertemplate="%{y}<br>%{x}: %{z:.3f}<extra></extra>",
            )
        )
        fig.update_layout(height=max(280, 40 * len(means.index) + 140), margin=dict(t=20, b=40))
        fig.update_xaxes(tickangle=-30, automargin=True, showgrid=False)
        fig.update_yaxes(automargin=True, autorange="reversed", showgrid=False)
        _plot(fig, "post_mode_heatmap")

    pm = pass_metric(df, selected)
    if pm:
        pr = compute_pass_by_mode(df, pm, ctx.settings.pass_threshold, ctx.confidence)
        if not pr.empty:
            st.subheader("Pass rate by failure mode")
            st.caption(
                f"{_label(pm)} ≥ {ctx.settings.pass_threshold:g}; error bars are "
                f"{ctx.confidence * 100:.0f}% Wilson intervals. Worst mode first."
            )
            fig = go.Figure(
                go.Bar(
                    x=pr["type"], y=pr["rate"] * 100,
                    marker=dict(color=p["accent_fill"]),
                    error_y=dict(type="data", symmetric=False,
                                 array=(pr["high"] - pr["rate"]) * 100,
                                 arrayminus=(pr["rate"] - pr["low"]) * 100,
                                 color=p["muted"]),
                    customdata=np.stack([pr["passed"], pr["n"]], axis=-1),
                    hovertemplate="%{x}<br>%{y:.0f}% (%{customdata[0]}/%{customdata[1]})<extra></extra>",
                )
            )
            fig.update_layout(height=360, yaxis_title="Pass rate (%)", margin=dict(t=20, b=40), bargap=0.35)
            fig.update_yaxes(range=[0, 105])
            fig.update_xaxes(tickangle=-30, automargin=True)
            _plot(fig, "post_pass_by_mode")


# ---------------------------------------------------------------------------
# 5. Latency & cost
# ---------------------------------------------------------------------------
def _render_latency_cost(df: pd.DataFrame, ctx: RunContext, selected: List[str]) -> None:
    p = palette()
    ok = _successful(df)
    timings = ctx.timings
    if (timings is None or timings.empty) and "agent_latency_ms" in df.columns:
        timings = pd.DataFrame({"agent_s": _num(df, "agent_latency_ms") / 1000.0})
    pct = compute_latency_percentiles(timings) if timings is not None else pd.DataFrame()
    if not pct.empty:
        st.subheader("Stage latency (seconds)")
        st.dataframe(pct.round(2), width="stretch", hide_index=True)
        fig = go.Figure()
        for (col, name), color in zip(TIMING_STAGES, latency_colors()):
            if col in timings.columns and timings[col].notna().any():
                fig.add_trace(go.Box(x=timings[col], name=name, marker=dict(color=color), boxpoints="outliers"))
        fig.update_layout(height=280, xaxis_title="Seconds", showlegend=False, margin=dict(t=20, b=40))
        fig.update_yaxes(automargin=True)
        _plot(fig, "post_stage_box")

    if "agent_latency_ms" in df.columns and "type" in df.columns and ok.any():
        okdf = df[ok]
        st.subheader("Agent latency by failure mode")
        st.caption("Successful agent calls only, so timeouts do not skew the comparison.")
        fig = go.Figure()
        for mode in [m for m in ctx.modes if m in set(okdf["type"])] + [
            m for m in okdf["type"].unique() if m not in ctx.modes
        ]:
            fig.add_trace(go.Box(y=_num(okdf[okdf["type"] == mode], "agent_latency_ms"), name=mode,
                                 marker=dict(color=p["accent_fill"]), boxpoints="all", jitter=0.3, pointpos=0))
        fig.update_layout(height=360, yaxis_title="Agent latency (ms)", showlegend=False, margin=dict(t=20, b=40))
        fig.update_xaxes(tickangle=-30, automargin=True)
        _plot(fig, "post_lat_by_mode")

        drivers = [c for c in ("n_contexts", "output_tokens") if c in okdf.columns and _num(okdf, c).notna().sum() > 1]
        if drivers:
            cols = st.columns(len(drivers))
            for col, d in zip(cols, drivers):
                with col:
                    fig = go.Figure(go.Scatter(x=_num(okdf, d), y=_num(okdf, "agent_latency_ms"), mode="markers",
                                               marker=dict(color=p["accent"], size=8, opacity=0.7)))
                    fig.update_layout(height=300, title=f"Agent latency vs {d}", xaxis_title=d,
                                      yaxis_title="ms", margin=dict(t=50, b=40))
                    _plot(fig, f"post_lat_vs_{d}")

    metrics = [m for m in selected if m in df.columns]
    mc = compute_metric_cost(df, metrics)
    if not mc.empty:
        st.subheader("Judge cost per metric")
        st.caption("Mean per question. Expensive metrics that correlate strongly with cheaper ones are candidates to drop.")
        mc = mc.sort_values("latency_ms")
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Bar(x=mc["latency_ms"], y=mc["label"], orientation="h", marker=dict(color=p["amber"])))
            fig.update_layout(height=max(220, 26 * len(mc) + 80), title="Latency (ms)", margin=dict(t=50, b=30))
            fig.update_yaxes(automargin=True)
            _plot(fig, "post_metric_lat")
        with c2:
            fig = go.Figure(go.Bar(x=mc["tokens"], y=mc["label"], orientation="h", marker=dict(color=p["accent_fill"])))
            fig.update_layout(height=max(220, 26 * len(mc) + 80), title="Tokens (in + out)", margin=dict(t=50, b=30))
            fig.update_yaxes(automargin=True)
            _plot(fig, "post_metric_tokens")

    usage = compute_token_usage(df, metrics, ctx.gen_usage)
    if usage.empty:
        return
    split = {
        "Agent": float((usage["agent_in"] + usage["agent_out"]).sum()),
        "Judge (metrics)": float((usage["judge_in"] + usage["judge_out"]).sum()),
        "Question generator": float((usage["gen_in"] + usage["gen_out"]).sum()),
    }
    if sum(split.values()) == 0:
        st.caption("No token counts were reported, so cost cannot be shown.")
        return
    st.subheader("Tokens & cost")
    fig = go.Figure()
    for (name, v), color in zip(split.items(), colorway()):
        fig.add_trace(go.Bar(x=[v], y=["tokens"], name=f"{name} ({v / sum(split.values()) * 100:.0f}%)",
                             orientation="h", marker=dict(color=color)))
    fig.update_layout(barmode="stack", height=170, margin=dict(t=40, b=30),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    fig.update_yaxes(showticklabels=False)
    _plot(fig, "post_token_split")
    if ctx.settings.has_prices:
        cost = compute_cost(usage, ctx.settings)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total cost", f"${cost.sum():.4f}")
        c2.metric("Cost / question", f"${cost.mean():.4f}")
        pm = pass_metric(df, selected)
        if pm:
            n_pass = int((_num(df, pm) >= ctx.settings.pass_threshold).sum())
            c3.metric("Cost / passing answer", f"${cost.sum() / n_pass:.4f}" if n_pass else "—",
                      help=f"Total cost ÷ questions with {_label(pm)} ≥ {ctx.settings.pass_threshold:g}.")
    else:
        st.caption("Set input_token_price_per_million_tokens / output_token_price_per_million_tokens in agent.yaml and llm.yaml to see costs.")


# ---------------------------------------------------------------------------
# 6. Metric diagnostics
# ---------------------------------------------------------------------------
def _render_diagnostics(df: pd.DataFrame, ctx: RunContext, selected: List[str]) -> None:
    p = palette()
    metrics = score_metrics(df, selected)
    corr = compute_metric_correlation(df, metrics)
    if not corr.empty:
        st.subheader("Metric correlation (Spearman)")
        st.caption("Pairs above ~0.9 measure nearly the same thing; one of them can usually be dropped.")
        labels = [_label(m) for m in corr.index]
        z = corr.values
        fig = go.Figure(
            go.Heatmap(
                z=z, x=labels, y=labels,
                text=[["" if np.isnan(v) else f"{v:.2f}" for v in row] for row in z],
                texttemplate="%{text}", zmin=-1, zmax=1,
                colorscale=[[0.0, p["amber"]], [0.5, p["inner"]], [1.0, p["accent"]]],
                colorbar=dict(thickness=12),
                hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
            )
        )
        fig.update_layout(height=max(320, 34 * len(labels) + 140), margin=dict(t=20, b=40))
        fig.update_xaxes(tickangle=-40, automargin=True, showgrid=False)
        fig.update_yaxes(automargin=True, autorange="reversed", showgrid=False)
        _plot(fig, "post_corr")

    rates = compute_metric_failure_rates(df, selected)
    if not rates.empty and rates["n"].iloc[0] > 0:
        st.subheader("Metric missing / error rate")
        st.caption("Share of successful agent calls where the metric has no value.")
        fig = go.Figure(
            go.Bar(x=rates["label"], y=rates["rate"] * 100, marker=dict(color=p["amber"]),
                   text=[f"{r * 100:.0f}%" for r in rates["rate"]], textposition="outside", cliponaxis=False)
        )
        fig.update_layout(height=320, yaxis_title="% of questions", margin=dict(t=20, b=40), bargap=0.35)
        fig.update_yaxes(range=[0, max(10, float(rates["rate"].max() * 100) * 1.25)])
        fig.update_xaxes(tickangle=-30, automargin=True)
        _plot(fig, "post_metric_fail")
        if "type" in df.columns:
            neg_rank = [m for m in selected if m in PER_QUESTION_RANKING]
            if neg_rank and (df["type"] == NEGATIVE_MODE).any():
                st.caption(
                    "Ranking metrics are intentionally empty on unsupported questions "
                    "(there is no relevant chunk to rank)."
                )

    render_convergence(df, selected, ctx.confidence, key_prefix="post_conv")

    summary = compute_metric_summary(df, metrics, ctx.confidence, weight_by_type=ctx.weight_by_type)
    if not summary.empty:
        st.subheader("Observed margin of error")
        rows = []
        for r in summary.itertuples():
            row = {
                "metric": r.label,
                "direction": _direction(r.metric),
                "n": r.n,
                "mean": r.mean,
                "observed σ": r.std,
                "MoE (±)": r.moe,
            }
            if r.metric in PER_QUESTION_RANKING and not ctx.weight_by_type:
                lo, hi = bootstrap_ci(_num(df, r.metric), ctx.confidence)
                row["CI"] = f"{lo:.3f}–{hi:.3f} (bootstrap)"
            else:
                row["CI"] = "—" if np.isnan(r.ci_low) else f"{r.ci_low:.3f}–{r.ci_high:.3f}"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows).round(4), width="stretch", hide_index=True)
        st.caption(
            "Mean over question types with equal weight; the MoE combines the observed σ of each type."
            if ctx.weight_by_type
            else "MoE uses each metric's observed σ. Ranking metrics are not normally distributed "
            "per question, so their CI is a percentile bootstrap of the mean."
        )


# ---------------------------------------------------------------------------
# 7. Drill-down
# ---------------------------------------------------------------------------
def _render_drilldown(df: pd.DataFrame, ctx: RunContext, selected: List[str]) -> None:
    metrics = score_metrics(df, selected)
    st.subheader("Question drill-down")
    c1, c2, c3 = st.columns([2, 2, 1])
    modes = ["All"] + [m for m in ctx.modes if "type" in df.columns and m in set(df["type"])]
    mode = c1.selectbox("Failure mode", modes, key="post_dd_mode")
    default_metric = pass_metric(df, selected)
    options = metrics or ["(none)"]
    metric = c2.selectbox(
        "Sort by metric (worst first)",
        options,
        index=options.index(default_metric) if default_metric in options else 0,
        format_func=lambda m: _label(m),
        key="post_dd_metric",
    )
    k = c3.number_input("Rows", min_value=1, max_value=max(1, len(df)), value=min(10, len(df)), key="post_dd_k")

    view = df if mode == "All" else df[df["type"] == mode]
    if metric in view.columns:
        vals = _num(view, metric)
        ascending = metric not in INVERT_FOR_HEALTH
        view = view.assign(_sort=vals).sort_values("_sort", ascending=ascending, na_position="last").drop(columns="_sort")
    view = view.head(int(k))

    table_cols = [c for c in ("type", metric, "first_relevant_rank", "question", "generation_answer", "answer") if c in view.columns]
    table = view[table_cols].copy()
    table.insert(0, "#", [int(df.index.get_loc(i)) + 1 for i in view.index])
    for c in ("question", "generation_answer", "answer"):
        if c in table.columns:
            table[c] = table[c].map(lambda t: _truncate(t, 140))
    st.dataframe(table, width="stretch", hide_index=True)

    for i, (idx, row) in enumerate(view.iterrows()):
        n = int(df.index.get_loc(idx)) + 1
        score = _num(view, metric).loc[idx] if metric in view.columns else float("nan")
        head = f"#{n} · {row.get('type', '')} · {_label(metric)} " + ("—" if pd.isna(score) else f"{score:.3f}")
        with st.expander(head, expanded=False):
            st.markdown(f"**Question**\n\n{row.get('question', '')}")
            a, b = st.columns(2)
            a.markdown(f"**Agent answer**\n\n{row.get('generation_answer', '')}")
            b.markdown(f"**Reference answer**\n\n{row.get('answer', '')}")
            if not _successful(view.loc[[idx]]).iloc[0]:
                st.error(f"Agent error: {row.get('agent_error', '')}")
            scores = {m: _num(view, m).loc[idx] for m in metrics if pd.notna(_num(view, m).loc[idx])}
            if scores:
                st.caption(" · ".join(f"{_label(m)} {v:.3f}" for m, v in scores.items()))
            chunks = parse_generation_chunks(row.get("generation_chunks")) if "generation_chunks" in view.columns else []
            if chunks:
                golds = _parse_list(row.get("gold_chunks"))
                flags = (
                    chunk_relevance_flags(golds, str(row.get("answer", "")), chunks, ctx.relevance_threshold)
                    if row.get("type") != NEGATIVE_MODE
                    else [None] * len(chunks)
                )
                st.markdown("**Retrieved chunks**")
                for j, (c, flag) in enumerate(zip(chunks, flags), start=1):
                    tag = "" if flag is None else (
                        '<i class="fa-solid fa-circle-check"></i> relevant · ' if flag
                        else '<i class="fa-solid fa-circle-xmark"></i> not relevant · '
                    )
                    score_txt = c.get("score") if isinstance(c, dict) else None
                    st.caption(f"{j}. {tag}score {html.escape(str(score_txt))}", unsafe_allow_html=True)
                    st.text(_truncate(chunk_to_text(c), 600))
            golds = _parse_list(row.get("gold_chunks"))
            if golds:
                st.markdown("**Gold chunks**")
                for g in golds:
                    st.text(_truncate(g, 600))

    st.download_button(
        "Download results CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name="on_the_fly_results.csv",
        mime="text/csv",
        key="post_dd_download",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
@st.fragment
def render_post_run_tabs(df: pd.DataFrame, ctx: Optional[RunContext] = None) -> None:
    """Draw the tabs. Runs as a fragment: using a widget in a tab redraws only the
    tabs, whereas a full script rerun on Screen 3 would start a new evaluation."""
    if df is None or df.empty:
        return
    ctx = ctx or RunContext()
    selected = [m for m in (ctx.selected or infer_selected(df)) if m in df.columns]
    tabs = st.tabs(
        [
            "Overview",
            "Retrieval",
            "Generation",
            "Failure modes",
            "Latency & cost",
            "Metric diagnostics",
            "Drill-down",
        ],
        key="otf_post_tabs",  # tab icons are set per position in theme.py
    )
    renderers = [
        lambda: _render_overview(df, ctx, selected),
        lambda: _render_retrieval(df, ctx),
        lambda: _render_generation(df, ctx, selected),
        lambda: _render_failure_modes(df, ctx, selected),
        lambda: _render_latency_cost(df, ctx, selected),
        lambda: _render_diagnostics(df, ctx, selected),
        lambda: _render_drilldown(df, ctx, selected),
    ]
    for tab, render in zip(tabs, renderers):
        with tab:
            try:
                render()
            except Exception as exc:  # one broken panel must not hide the others
                st.error(f"Could not render this tab: {exc}")
