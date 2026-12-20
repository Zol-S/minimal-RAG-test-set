"""Additional live-dashboard panels for the on-the-fly evaluator.

These panels sit alongside the original charts in ``charts.py`` (which are left
unchanged) and are re-rendered after every evaluated question:

1. Score cards       – running mean ± CI per selected metric (observed σ),
                       Δ vs the previous run and questions needed for the target MoE.
2. Failure-mode map  – mean score per metric × failure mode, plus abstention rates.
3. Convergence       – running mean with a confidence band, one panel per metric.
4. Attribution       – retrieval miss / generation miss / hallucination / correct.
5. Run health        – agent success, skipped iterations, per-metric failure rate.
6. Cost & tokens     – agent / judge / generator tokens, cost and projected cost.
7. Pass rate         – share of questions above a threshold + worst questions.

The ``compute_*`` functions are pure (pandas in, pandas out) so they can be
unit-tested without Streamlit; the ``render_*`` functions draw them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core.data_prep import chunk_to_text
from ui.common import INVERT_FOR_HEALTH, _z
from ui.evaluator.constants import METRIC_CATALOG
from ui.evaluator.theme import colorway, palette, style_fig

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
METRIC_LABELS: Dict[str, str] = {k: label for k, label, *_ in METRIC_CATALOG}

#: Failure mode whose questions cannot be answered from the corpus.
NEGATIVE_MODE = "negative_unsupported_questions"

#: Phrases that mark an answer as an abstention ("I don't know").
ABSTENTION_PATTERNS = [
    r"\b(i|we) (do not|don't|cannot|can't|could not|couldn't) (know|find|answer|determine|say)\b",
    r"\b(no|not enough|insufficient) (relevant )?(information|data|details|context|evidence)\b",
    r"\bnot (mentioned|specified|stated|provided|covered|included|available|addressed|described)\b",
    r"\b(does|do|did) not (mention|specify|state|provide|contain|include|cover|say)\b",
    r"\b(doesn't|don't|didn't) (mention|specify|state|provide|contain|include|cover|say)\b",
    r"\bunable to (find|answer|determine|locate)\b",
    r"\bnot (in|within|part of) the (provided |given |available )?(context|documents?|documentation|sources?|passages?)\b",
    r"\bno (answer|mention|reference) (to|of|for|in)\b",
]
_ABSTENTION_RE = re.compile("|".join(ABSTENTION_PATTERNS), re.IGNORECASE)

#: Signals used by the attribution panel, in order of preference.
CORRECTNESS_METRICS = ("answer_accuracy", "factual_correctness", "nonllm_string_similarity")
RETRIEVAL_SIGNAL_METRICS = ("context_recall", "context_entities_recall", "mrr", "ndcg@5")
FAITHFULNESS_METRICS = ("faithfulness", "response_groundedness")
#: Preferred metric for the pass-rate panel.
PASS_METRIC_PREFERENCE = ("answer_accuracy", "factual_correctness", "faithfulness")

ATTRIBUTION_ORDER = [
    "Correct",
    "Correct but unsupported",
    "Retrieval miss",
    "Generation miss",
    "Hallucination",
    "Agent error",
    "Unscored",
]


@dataclass
class DashboardSettings:
    """User-tunable settings for the extra panels (set on screen 2)."""

    pass_threshold: float = 0.7
    signal_threshold: float = 0.5
    agent_price_in: float = 0.0  # USD per 1M input tokens
    agent_price_out: float = 0.0
    judge_price_in: float = 0.0
    judge_price_out: float = 0.0

    @property
    def has_prices(self) -> bool:
        return any(
            p > 0
            for p in (self.agent_price_in, self.agent_price_out, self.judge_price_in, self.judge_price_out)
        )


@dataclass
class RunHealth:
    """Counts what happened to every attempted iteration, including skipped ones."""

    attempted: int = 0
    skipped: Dict[str, int] = field(default_factory=dict)
    skipped_by_mode: Dict[str, int] = field(default_factory=dict)

    def skip(self, reason: str, mode: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1
        self.skipped_by_mode[mode] = self.skipped_by_mode.get(mode, 0) + 1

    @property
    def n_skipped(self) -> int:
        return sum(self.skipped.values())


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def _label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric)


def score_metrics(df: pd.DataFrame, selected: Iterable[str]) -> List[str]:
    """Selected metrics that already have at least one numeric value."""
    if df is None or df.empty:
        return []
    return [m for m in selected if m in df.columns and _num(df, m).notna().any()]


def _first_available(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    for m in candidates:
        if m in df.columns and _num(df, m).notna().any():
            return m
    return None


def _successful(df: pd.DataFrame) -> pd.Series:
    if "agent_success" not in df.columns:
        return pd.Series(True, index=df.index)
    return df["agent_success"].astype(str).str.lower().isin(["true", "1", "1.0"])


def is_abstention(text: Any) -> bool:
    """True when the agent's answer declines to answer."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return False
    return bool(_ABSTENTION_RE.search(str(text)))


def _truncate(text: Any, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _top_chunk_text(chunks: Any) -> str:
    if isinstance(chunks, list) and chunks:
        return chunk_to_text(chunks[0])
    return ""


# ---------------------------------------------------------------------------
# 1. Score cards
# ---------------------------------------------------------------------------
def compute_metric_summary(
    df: pd.DataFrame,
    metrics: Sequence[str],
    confidence: float,
    target_moe: Optional[float] = None,
    baseline: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Mean, observed σ, CI, MoE and questions needed per metric."""
    z = _z(confidence)
    rows = []
    for m in metrics:
        s = _num(df, m).dropna()
        n = int(s.count())
        if n == 0:
            continue
        mean = float(s.mean())
        std = float(s.std(ddof=1)) if n > 1 else float("nan")
        moe = z * std / math.sqrt(n) if n > 1 else float("nan")
        n_needed = (
            int(math.ceil((z * std / target_moe) ** 2))
            if target_moe and n > 1 and std > 0
            else (n if n > 1 and std == 0 else None)
        )
        base_mean = None
        if baseline is not None and m in baseline.columns:
            b = _num(baseline, m).dropna()
            base_mean = float(b.mean()) if not b.empty else None
        rows.append(
            {
                "metric": m,
                "label": _label(m),
                "n": n,
                "mean": mean,
                "std": std,
                "ci_low": max(0.0, mean - moe) if not np.isnan(moe) else float("nan"),
                "ci_high": min(1.0, mean + moe) if not np.isnan(moe) else float("nan"),
                "moe": moe,
                "n_needed": n_needed,
                "baseline_mean": base_mean,
                "lower_is_better": m in INVERT_FOR_HEALTH,
            }
        )
    return pd.DataFrame(rows)


def render_score_cards(
    df: pd.DataFrame,
    selected: Sequence[str],
    confidence: float,
    target_moe: Optional[float],
    baseline: Optional[pd.DataFrame] = None,
) -> None:
    metrics = score_metrics(df, selected)
    if not metrics:
        return
    summary = compute_metric_summary(df, metrics, confidence, target_moe, baseline)
    if summary.empty:
        return
    st.subheader("Scores so far")
    caption = (
        f"Mean ± {confidence * 100:.0f}% confidence interval using the observed σ "
        "of each metric."
    )
    if baseline is not None:
        caption += " Δ compares with the previous run stored in the output file."
    st.caption(caption)

    per_row = 4
    records = summary.to_dict("records")
    for start in range(0, len(records), per_row):
        cols = st.columns(per_row)
        for col, r in zip(cols, records[start : start + per_row]):
            ci = (
                f"CI {r['ci_low']:.3f}–{r['ci_high']:.3f} · n={r['n']}"
                if not np.isnan(r["ci_low"])
                else f"n={r['n']}"
            )
            delta = None
            if r["baseline_mean"] is not None and pd.notna(r["baseline_mean"]):
                delta = f"{r['mean'] - r['baseline_mean']:+.3f}"
            col.metric(
                r["label"],
                f"{r['mean']:.3f}",
                delta=delta,
                delta_color="inverse" if r["lower_is_better"] else "normal",
                help=ci,
            )
            col.caption(ci)

    if target_moe:
        table = summary[["label", "n", "std", "moe", "n_needed"]].rename(
            columns={
                "label": "metric",
                "std": "observed σ",
                "moe": "observed MoE (±)",
                "n_needed": f"questions needed for ±{target_moe:g}",
            }
        )
        with st.expander("Observed margin of error per metric", expanded=False):
            st.dataframe(table, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# 2. Score by failure mode + abstention
# ---------------------------------------------------------------------------
def compute_score_by_mode(
    df: pd.DataFrame, metrics: Sequence[str], modes: Sequence[str]
) -> pd.DataFrame:
    """Mean score per metric (rows) × failure mode (columns); NaN where unseen."""
    if df is None or df.empty or "type" not in df.columns or not metrics:
        return pd.DataFrame()
    data = {m: _num(df, m) for m in metrics}
    frame = pd.DataFrame(data)
    frame["type"] = df["type"].values
    means = frame.groupby("type")[list(metrics)].mean()
    present = [m for m in modes if m in means.index]
    return means.reindex(present).T


def compute_abstention(df: pd.DataFrame) -> Dict[str, Any]:
    """Abstention rate on unanswerable questions (should be high) and on the
    other questions (false abstentions, should be low)."""
    out: Dict[str, Any] = {
        "negative_n": 0,
        "negative_rate": float("nan"),
        "other_n": 0,
        "other_rate": float("nan"),
    }
    if df is None or df.empty or "generation_answer" not in df.columns or "type" not in df.columns:
        return out
    ok = df[_successful(df)]
    abst = ok["generation_answer"].apply(is_abstention)
    neg = ok["type"] == NEGATIVE_MODE
    if neg.any():
        out["negative_n"] = int(neg.sum())
        out["negative_rate"] = float(abst[neg].mean())
    if (~neg).any():
        out["other_n"] = int((~neg).sum())
        out["other_rate"] = float(abst[~neg].mean())
    return out


def render_score_by_mode(
    df: pd.DataFrame, selected: Sequence[str], modes: Sequence[str], key_prefix: str = "live"
) -> None:
    metrics = score_metrics(df, selected)
    grid = compute_score_by_mode(df, metrics, modes)
    if grid.empty:
        return
    st.subheader("Score by failure mode")
    p = palette()
    z = grid.values.astype(float)
    text = [["" if np.isnan(v) else f"{v:.2f}" for v in row] for row in z]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=list(grid.columns),
            y=[_label(m) for m in grid.index],
            text=text,
            texttemplate="%{text}",
            colorscale=[[0.0, p["amber"]], [0.5, p["inner"]], [1.0, p["accent"]]],
            zmin=0,
            zmax=1,
            hovertemplate="%{y}<br>%{x}: %{z:.3f}<extra></extra>",
            colorbar=dict(title="mean", thickness=12),
        )
    )
    fig.update_layout(height=max(260, 34 * len(grid.index) + 140), margin=dict(t=20, b=40))
    fig.update_xaxes(tickangle=-30, automargin=True, showgrid=False)
    fig.update_yaxes(automargin=True, autorange="reversed", showgrid=False)
    style_fig(fig)
    st.plotly_chart(fig, width="stretch", theme=None, key=f"{key_prefix}_mode_heatmap")

    ab = compute_abstention(df)
    if ab["negative_n"] or ab["other_n"]:
        c1, c2 = st.columns(2)
        c1.metric(
            "Abstention on unsupported questions",
            "—" if np.isnan(ab["negative_rate"]) else f"{ab['negative_rate'] * 100:.0f}%",
            help="Share of negative_unsupported_questions where the agent declined to answer. Higher is better.",
        )
        c1.caption(f"n={ab['negative_n']} · higher is better")
        c2.metric(
            "False abstention on answerable questions",
            "—" if np.isnan(ab["other_rate"]) else f"{ab['other_rate'] * 100:.0f}%",
            help="Share of answerable questions where the agent said it could not answer. Lower is better.",
        )
        c2.caption(f"n={ab['other_n']} · lower is better")


# ---------------------------------------------------------------------------
# 3. Convergence
# ---------------------------------------------------------------------------
def compute_running_stats(series: pd.Series, confidence: float) -> pd.DataFrame:
    """Running mean and CI band over the non-missing values, in processing order.

    ``row`` is the 1-based question number the value belongs to.
    """
    s = pd.to_numeric(series, errors="coerce").reset_index(drop=True)
    rows = pd.Series(np.arange(1, len(s) + 1))
    mask = s.notna()
    vals, rows = s[mask].reset_index(drop=True), rows[mask].reset_index(drop=True)
    if vals.empty:
        return pd.DataFrame(columns=["row", "n", "mean", "low", "high"])
    n = pd.Series(np.arange(1, len(vals) + 1), dtype=float)
    mean = vals.expanding().mean()
    std = vals.expanding().std(ddof=1)
    moe = _z(confidence) * std / np.sqrt(n)
    return pd.DataFrame(
        {
            "row": rows,
            "n": n.astype(int),
            "mean": mean,
            "low": (mean - moe).clip(lower=0),
            "high": (mean + moe).clip(upper=1),
        }
    )


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def render_convergence(
    df: pd.DataFrame, selected: Sequence[str], confidence: float, key_prefix: str = "live"
) -> None:
    metrics = score_metrics(df, selected)
    if not metrics or len(df) < 2:
        return
    st.subheader("Convergence of running means")
    st.caption(
        f"Running mean with its {confidence * 100:.0f}% confidence band. A flat line "
        "inside a narrow band means more questions will barely move the score."
    )
    n_cols = 3 if len(metrics) > 4 else 2 if len(metrics) > 1 else 1
    n_rows = math.ceil(len(metrics) / n_cols)
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=[_label(m) for m in metrics],
        shared_xaxes=True,
        vertical_spacing=min(0.12, 0.6 / max(n_rows, 1)),
        horizontal_spacing=0.06,
    )
    colors = colorway()
    for i, m in enumerate(metrics):
        r, c = i // n_cols + 1, i % n_cols + 1
        stats = compute_running_stats(df[m], confidence)
        color = colors[i % len(colors)]
        band = stats.dropna(subset=["low", "high"])
        if not band.empty:
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([band["row"], band["row"][::-1]]),
                    y=pd.concat([band["high"], band["low"][::-1]]),
                    fill="toself",
                    fillcolor=_rgba(color, 0.18),
                    line=dict(width=0),
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=r,
                col=c,
            )
        fig.add_trace(
            go.Scatter(
                x=stats["row"],
                y=stats["mean"],
                mode="lines",
                line=dict(color=color, width=2),
                name=_label(m),
                hovertemplate="question %{x}<br>mean %{y:.3f}<extra></extra>",
                showlegend=False,
            ),
            row=r,
            col=c,
        )
    fig.update_yaxes(range=[0, 1.02])
    fig.update_layout(height=max(260, 210 * n_rows), margin=dict(t=40, b=30))
    style_fig(fig)
    fig.update_annotations(font=dict(size=13, color=palette()["muted"]))
    st.plotly_chart(fig, width="stretch", theme=None, key=f"{key_prefix}_convergence")


# ---------------------------------------------------------------------------
# 4. Retrieval vs generation attribution
# ---------------------------------------------------------------------------
def _attribute_row(
    row: pd.Series,
    ok: bool,
    correctness: Optional[str],
    retrieval: Optional[str],
    faithfulness: Optional[str],
    threshold: float,
) -> str:
    if not ok:
        return "Agent error"

    def val(col: Optional[str]) -> float:
        if col is None:
            return float("nan")
        try:
            v = float(row.get(col))
        except (TypeError, ValueError):
            return float("nan")
        return v

    faith = val(faithfulness)
    unfaithful = not np.isnan(faith) and faith < threshold

    if row.get("type") == NEGATIVE_MODE:
        # The right behaviour is to decline: answering means inventing an answer.
        return "Correct" if is_abstention(row.get("generation_answer")) else "Hallucination"

    corr = val(correctness)
    if np.isnan(corr):
        return "Unscored"
    if corr >= threshold:
        return "Correct but unsupported" if unfaithful else "Correct"
    ret = val(retrieval)
    if not np.isnan(ret) and ret < threshold:
        return "Retrieval miss"
    if unfaithful:
        return "Hallucination"
    if np.isnan(ret) and np.isnan(faith):
        return "Unscored"
    return "Generation miss"


def compute_attribution(df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """One bucket per row. Columns: ``type``, ``bucket``."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["type", "bucket"])
    correctness = _first_available(df, CORRECTNESS_METRICS)
    retrieval = _first_available(df, RETRIEVAL_SIGNAL_METRICS)
    faithfulness = _first_available(df, FAITHFULNESS_METRICS)
    ok = _successful(df)
    buckets = [
        _attribute_row(row, bool(ok.iloc[i]), correctness, retrieval, faithfulness, threshold)
        for i, (_, row) in enumerate(df.iterrows())
    ]
    types = df["type"] if "type" in df.columns else pd.Series("all", index=df.index)
    return pd.DataFrame({"type": types.values, "bucket": buckets})


def attribution_signals(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    return {
        "correctness": _first_available(df, CORRECTNESS_METRICS),
        "retrieval": _first_available(df, RETRIEVAL_SIGNAL_METRICS),
        "faithfulness": _first_available(df, FAITHFULNESS_METRICS),
    }


def render_attribution(
    df: pd.DataFrame, modes: Sequence[str], threshold: float, key_prefix: str = "live"
) -> None:
    attr = compute_attribution(df, threshold)
    if attr.empty:
        return
    st.subheader("Where answers go wrong")
    sig = attribution_signals(df)
    st.caption(
        "Each question is put into one bucket (threshold "
        f"{threshold:g}): correctness from **{sig['correctness'] or '—'}**, retrieval from "
        f"**{sig['retrieval'] or '—'}**, faithfulness from **{sig['faithfulness'] or '—'}**. "
        "On unsupported questions, declining counts as correct and answering as a hallucination."
    )
    counts = attr.groupby(["type", "bucket"]).size().unstack(fill_value=0)
    order_modes = [m for m in modes if m in counts.index] + [
        m for m in counts.index if m not in modes
    ]
    counts = counts.reindex(order_modes)
    p = palette()
    bucket_colors = {
        "Correct": p["accent"],
        "Correct but unsupported": p["accent_fill"],
        "Retrieval miss": "#8FA6C4",
        "Generation miss": p["amber_text"],
        "Hallucination": p["amber"],
        "Agent error": "#6E86A6",
        "Unscored": p["border"],
    }
    totals = attr["bucket"].value_counts()
    fig = go.Figure()
    for b in ATTRIBUTION_ORDER:
        if b not in counts.columns:
            continue
        fig.add_trace(
            go.Bar(
                x=counts.index,
                y=counts[b],
                name=f"{b} ({int(totals.get(b, 0))})",
                marker=dict(color=bucket_colors[b]),
                hovertemplate=f"{b}<br>%{{x}}: %{{y}}<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="stack",
        height=420,
        xaxis_title="Failure mode",
        yaxis_title="Questions",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=40, b=40),
        bargap=0.35,
    )
    fig.update_xaxes(tickangle=-30, automargin=True)
    style_fig(fig)
    st.plotly_chart(fig, width="stretch", theme=None, key=f"{key_prefix}_attribution")


# ---------------------------------------------------------------------------
# 5. Run health
# ---------------------------------------------------------------------------
def compute_metric_failure_rates(df: pd.DataFrame, selected: Sequence[str]) -> pd.DataFrame:
    """Per metric: share of successful agent calls where the metric is missing or errored."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["metric", "label", "missing", "errors", "n", "rate"])
    ok = df[_successful(df)]
    n = len(ok)
    rows = []
    for m in selected:
        values = _num(ok, m)
        missing = int(values.isna().sum()) if n else 0
        err_col = f"{m}_error"
        errors = (
            int(ok[err_col].notna().sum() - (ok[err_col].astype(str).str.strip() == "").sum())
            if err_col in ok.columns
            else 0
        )
        rows.append(
            {
                "metric": m,
                "label": _label(m),
                "missing": missing,
                "errors": errors,
                "n": n,
                "rate": missing / n if n else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def render_run_health(
    df: pd.DataFrame, health: RunHealth, selected: Sequence[str], key_prefix: str = "live"
) -> None:
    if health.attempted == 0:
        return
    st.subheader("Run health")
    n_scored = 0 if df is None else len(df)
    ok_rate = float(_successful(df).mean()) if df is not None and not df.empty else float("nan")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Attempted", health.attempted)
    c2.metric("Recorded", n_scored)
    c3.metric("Skipped", health.n_skipped, help="Iterations dropped before a row was written.")
    c4.metric("Agent success rate", "—" if np.isnan(ok_rate) else f"{ok_rate * 100:.0f}%")

    rates = compute_metric_failure_rates(df, selected) if df is not None else pd.DataFrame()
    if not rates.empty and rates["n"].iloc[0] > 0:
        fig = go.Figure(
            go.Bar(
                x=rates["label"],
                y=rates["rate"] * 100,
                marker=dict(color=palette()["amber"]),
                text=[f"{r * 100:.0f}%" for r in rates["rate"]],
                textposition="outside",
                cliponaxis=False,
                customdata=np.stack([rates["missing"], rates["errors"], rates["n"]], axis=-1),
                hovertemplate=(
                    "%{x}<br>missing %{customdata[0]} of %{customdata[2]}"
                    "<br>with error message %{customdata[1]}<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            title="Metric missing / error rate (successful agent calls)",
            yaxis_title="% of questions",
            height=340,
            margin=dict(t=50, b=40),
            bargap=0.35,
        )
        fig.update_yaxes(range=[0, max(10, float(rates["rate"].max() * 100) * 1.25)])
        fig.update_xaxes(tickangle=-30, automargin=True)
        style_fig(fig)
        st.plotly_chart(fig, width="stretch", theme=None, key=f"{key_prefix}_metric_fail")

    if health.skipped:
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Skipped by reason")
            st.dataframe(
                pd.DataFrame(
                    sorted(health.skipped.items(), key=lambda kv: -kv[1]), columns=["reason", "count"]
                ),
                width="stretch",
                hide_index=True,
            )
        with c2:
            st.caption("Skipped by failure mode")
            st.dataframe(
                pd.DataFrame(
                    sorted(health.skipped_by_mode.items(), key=lambda kv: -kv[1]),
                    columns=["failure mode", "count"],
                ),
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# 6. Cost & tokens
# ---------------------------------------------------------------------------
def compute_token_usage(
    df: pd.DataFrame,
    metrics: Sequence[str],
    gen_usage: Optional[Sequence[Dict[str, float]]] = None,
) -> pd.DataFrame:
    """Per-question tokens for the agent, the judge (metric LLM calls) and the
    question generator. Columns: row, agent_in/out, judge_in/out, gen_in/out."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"row": np.arange(1, len(df) + 1)})
    out["agent_in"] = _num(df, "input_tokens").fillna(0).values
    out["agent_out"] = _num(df, "output_tokens").fillna(0).values
    judge_in = np.zeros(len(df))
    judge_out = np.zeros(len(df))
    for m in metrics:
        judge_in += _num(df, f"{m}_input_tokens").fillna(0).values
        judge_out += _num(df, f"{m}_output_tokens").fillna(0).values
    out["judge_in"] = judge_in
    out["judge_out"] = judge_out
    gen = list(gen_usage or [])[: len(df)]
    gen += [{}] * (len(df) - len(gen))
    out["gen_in"] = [float(g.get("input", 0) or 0) for g in gen]
    out["gen_out"] = [float(g.get("output", 0) or 0) for g in gen]
    if "llm_calls" in df.columns:
        out["agent_llm_calls"] = _num(df, "llm_calls").values
    return out


def compute_cost(usage: pd.DataFrame, settings: DashboardSettings) -> pd.Series:
    """Cost per question in USD. The question generator is priced like the judge."""
    if usage.empty:
        return pd.Series(dtype=float)
    per_m = 1_000_000.0
    return (
        usage["agent_in"] * settings.agent_price_in
        + usage["agent_out"] * settings.agent_price_out
        + (usage["judge_in"] + usage["gen_in"]) * settings.judge_price_in
        + (usage["judge_out"] + usage["gen_out"]) * settings.judge_price_out
    ) / per_m


def _fmt_tokens(n: float) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return f"{n:.0f}"


def render_cost_panel(
    df: pd.DataFrame,
    selected: Sequence[str],
    settings: DashboardSettings,
    gen_usage: Sequence[Dict[str, float]],
    questions_remaining: Optional[int],
    key_prefix: str = "live",
) -> None:
    usage = compute_token_usage(df, selected, gen_usage)
    if usage.empty:
        return
    tok_cols = ["agent_in", "agent_out", "judge_in", "judge_out", "gen_in", "gen_out"]
    per_q = usage[tok_cols].sum(axis=1)
    if per_q.sum() == 0:
        st.subheader("Cost & tokens")
        st.caption(
            "No token counts reported yet: the agent's `input_tokens` / `output_tokens` "
            "telemetry and the metrics' token columns are empty."
        )
        return
    st.subheader("Cost & tokens")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total tokens", _fmt_tokens(per_q.sum()))
    c2.metric("Tokens / question", _fmt_tokens(per_q.mean()))
    if "agent_llm_calls" in usage.columns and usage["agent_llm_calls"].notna().any():
        c3.metric("Agent LLM calls / question", f"{usage['agent_llm_calls'].mean():.1f}")
    if settings.has_prices:
        cost = compute_cost(usage, settings)
        c4.metric("Cost so far", f"${cost.sum():.4f}")
        c5, c6, _, _ = st.columns(4)
        c5.metric("Cost / question", f"${cost.mean():.4f}")
        if questions_remaining is not None and questions_remaining > 0:
            c6.metric(
                "Projected total",
                f"${cost.sum() + cost.mean() * questions_remaining:.3f}",
                help=f"Cost so far + average cost × {questions_remaining} remaining questions.",
            )
    else:
        c4.caption("Set token prices on the configuration screen to see costs.")

    cum = usage[tok_cols].cumsum()
    series = [
        ("Agent", cum["agent_in"] + cum["agent_out"]),
        ("Judge (metrics)", cum["judge_in"] + cum["judge_out"]),
        ("Question generator", cum["gen_in"] + cum["gen_out"]),
    ]
    fig = go.Figure()
    for (name, y), color in zip(series, colorway()):
        if y.iloc[-1] == 0:
            continue
        fig.add_trace(
            go.Scatter(
                x=usage["row"],
                y=y,
                mode="lines",
                name=name,
                stackgroup="tokens",
                line=dict(color=color, width=1.5),
            )
        )
    fig.update_layout(
        title="Cumulative tokens",
        xaxis_title="Question # (processed order)",
        yaxis_title="Tokens",
        height=340,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=60, b=40),
    )
    style_fig(fig)
    st.plotly_chart(fig, width="stretch", theme=None, key=f"{key_prefix}_tokens")


# ---------------------------------------------------------------------------
# 7. Pass rate + worst questions
# ---------------------------------------------------------------------------
def pass_metric(df: pd.DataFrame, selected: Sequence[str]) -> Optional[str]:
    metrics = score_metrics(df, selected)
    for m in PASS_METRIC_PREFERENCE:
        if m in metrics:
            return m
    higher_better = [m for m in metrics if m not in INVERT_FOR_HEALTH]
    return higher_better[0] if higher_better else None


def compute_pass_rate(
    df: pd.DataFrame, metric: str, threshold: float, modes: Sequence[str]
) -> Dict[str, Any]:
    vals = _num(df, metric)
    scored = vals.notna()
    passed = vals >= threshold
    overall = float(passed[scored].mean()) if scored.any() else float("nan")
    by_mode: Dict[str, float] = {}
    if "type" in df.columns:
        for mode in list(modes) + [m for m in df["type"].dropna().unique() if m not in modes]:
            mask = scored & (df["type"] == mode)
            if mask.any():
                by_mode[mode] = float(passed[mask].mean())
    return {"overall": overall, "n": int(scored.sum()), "by_mode": by_mode}


def compute_worst_questions(df: pd.DataFrame, metric: str, k: int = 5) -> pd.DataFrame:
    vals = _num(df, metric)
    if vals.notna().sum() == 0:
        return pd.DataFrame()
    idx = vals.dropna().sort_values(kind="stable").index[:k]
    rows = []
    for i in idx:
        r = df.loc[i]
        rows.append(
            {
                "#": int(df.index.get_loc(i)) + 1,
                "failure mode": r.get("type", ""),
                metric: round(float(vals.loc[i]), 3),
                "question": _truncate(r.get("question"), 160),
                "agent answer": _truncate(r.get("generation_answer"), 200),
                "reference": _truncate(r.get("answer"), 160),
                "top retrieved chunk": _truncate(_top_chunk_text(r.get("generation_chunks")), 200),
            }
        )
    return pd.DataFrame(rows)


def render_pass_rate(
    df: pd.DataFrame,
    selected: Sequence[str],
    modes: Sequence[str],
    threshold: float,
    key_prefix: str = "live",
) -> None:
    metric = pass_metric(df, selected)
    if metric is None:
        return
    pr = compute_pass_rate(df, metric, threshold, modes)
    if pr["n"] == 0:
        return
    st.subheader("Pass rate")
    st.caption(f"A question passes when **{_label(metric)}** ≥ {threshold:g}.")
    c1, c2 = st.columns([1, 3])
    with c1:
        st.metric("Overall pass rate", f"{pr['overall'] * 100:.0f}%")
        st.caption(f"n={pr['n']}")
    with c2:
        if pr["by_mode"]:
            x = list(pr["by_mode"].keys())
            y = [v * 100 for v in pr["by_mode"].values()]
            fig = go.Figure(
                go.Bar(
                    x=x,
                    y=y,
                    marker=dict(color=palette()["accent_fill"]),
                    text=[f"{v:.0f}%" for v in y],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            fig.add_hline(
                y=pr["overall"] * 100,
                line=dict(color=palette()["amber"], dash="dash", width=1.5),
                annotation_text=f"overall {pr['overall'] * 100:.0f}%",
                annotation_position="top right",
                annotation_font=dict(size=11, color=palette()["amber_text"]),
            )
            fig.update_layout(
                yaxis_title="Pass rate (%)", height=320, margin=dict(t=30, b=40), bargap=0.35
            )
            fig.update_yaxes(range=[0, 112])
            fig.update_xaxes(tickangle=-30, automargin=True)
            style_fig(fig)
            st.plotly_chart(fig, width="stretch", theme=None, key=f"{key_prefix}_pass_rate")

    worst = compute_worst_questions(df, metric, k=5)
    if not worst.empty:
        st.caption(f"Lowest {len(worst)} questions by {_label(metric)}")
        st.dataframe(worst, width="stretch", hide_index=True)
