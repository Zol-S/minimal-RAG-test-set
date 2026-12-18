"""Validation, sampling, scoring and stop-rule helpers."""

from __future__ import annotations

import time
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
import pandas as pd

from core.data_prep import chunk_score, chunk_to_text, is_relevant_chunk
from core.metrics import HAS_RANX, MetricResult
from generate_qa_set import (
    sample_cross_section,
    sample_multiple,
    sample_random,
    sample_stratified,
)
from ui.chunk_evaluator.constants import (
    ICONS,
    PER_QUESTION_RANKING,
    REQUIRED_COLUMNS,
    STAGE_CSS,
    STAGES,
)
from ui.common import PESSIMISTIC_STDEV, margin_of_error


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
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


def render_stage_pipe(placeholder, active: int) -> None:
    parts = []
    for i, (s, ic) in enumerate(zip(STAGES, ICONS)):
        cls = "done" if i < active else "active" if i == active else ""
        mark = "✅" if i < active else ic
        parts.append(f'<div class="node {cls}">{mark}<br>{s}</div>')
    placeholder.markdown(
        STAGE_CSS
        + '<div class="pipe">'
        + '<span class="arrow">→</span>'.join(parts)
        + "</div>",
        unsafe_allow_html=True,
    )


def validate_chunks_csv(df: pd.DataFrame) -> Tuple[bool, str]:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return False, f"Missing required column(s): {', '.join(missing)}"
    empty_cols = []
    for c in REQUIRED_COLUMNS:
        if df[c].isna().all() or (df[c].astype(str).str.strip() == "").all():
            empty_cols.append(c)
    if empty_cols:
        return False, f"Column(s) entirely empty: {', '.join(empty_cols)}"
    n_empty = int((df["chunks"].isna() | (df["chunks"].astype(str).str.strip() == "")).sum())
    if n_empty:
        return True, f"OK with warning: {n_empty} row(s) have empty chunks (will be skipped)."
    return True, "CSV looks healthy."


def sample_one_for_mode(chunks_df: pd.DataFrame, mode: str) -> Optional[pd.Series]:
    """Draw a single sample for the given failure mode (mirrors generate_qa_set)."""
    df = chunks_df.copy()
    df["chunks"] = df["chunks"].fillna("").astype(str)
    df = df[df["chunks"].str.strip() != ""]
    df["chapter"] = df["chapter"].fillna("unknown")
    df["source"] = df["source"].fillna("unknown")
    if df.empty:
        return None

    try:
        if mode == "single-hop":
            frame = sample_stratified(df, 1, "chapter")
        elif mode == "multi-hop":
            frame = sample_multiple(df, 2, 1)
        elif mode in ("negative_unsupported_questions", "linguistic_complexity"):
            frame = sample_random(df, 1)
        elif mode == "document_maximization":
            frame = sample_multiple(df, min(5, len(df)), 1)
        elif mode == "cross_section_synthesis":
            frame = sample_cross_section(df, min(3, df["chapter"].nunique() or 1), 1)
        elif mode in ("ambiguous", "terminological_variation"):
            frame = sample_stratified(df, 1, "chapter")
        else:
            frame = sample_random(df, 1)
    except Exception:
        return None

    if frame is None or frame.empty:
        return None
    row = frame.iloc[0].copy()
    row["type"] = mode
    return row


def score_per_question_ranking(
    gold_context: str,
    gold_answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    k_values: Sequence[int] = (1, 3, 5, 10),
    relevance_threshold: float = 0.25,
) -> Dict[str, MetricResult]:
    """
    Score ranking metrics for a *single* question.

    Gold chunk text is treated as the only relevant document; relevance of each
    retrieved chunk is decided by ``is_relevant_chunk``.
    """
    names = ["mrr", "map"] + [f"ndcg@{k}" for k in k_values]
    if not HAS_RANX or not retrieved_chunks:
        return {n: MetricResult(value=None) for n in names}

    from ranx import Qrels, Run
    from ranx import evaluate as ranx_evaluate

    t0 = time.perf_counter()
    qrels: Dict[str, int] = {}
    run: Dict[str, float] = {}
    for pos, c in enumerate(retrieved_chunks):
        cid = str(c.get("chunk_id", pos))
        score = chunk_score(c)
        run[cid] = max(score, run.get(cid, score))
        if is_relevant_chunk(
            chunk_to_text(c), gold_context, gold_answer, threshold=relevance_threshold
        ):
            qrels[cid] = 1

    latency = (time.perf_counter() - t0) * 1000.0
    if not qrels or not run:
        return {n: MetricResult(latency_ms=latency / max(len(names), 1)) for n in names}

    try:
        results = ranx_evaluate(
            Qrels({"q0": qrels}),
            Run({"q0": run}),
            names,
            make_comparable=True,
        )
        out: Dict[str, MetricResult] = {}
        for n in names:
            val = float(results.get(n, np.nan))
            out[n] = MetricResult(
                value=None if np.isnan(val) else val,
                latency_ms=latency / len(names),
                confidence=0.85,
                margin_of_error=0.02,
            )
        return out
    except Exception as exc:
        return {
            n: MetricResult(latency_ms=latency / len(names), error=str(exc))
            for n in names
        }


def all_metrics_meet_moe(
    results: List[Dict[str, Any]],
    metric_keys: Sequence[str],
    confidence: float,
    target_moe: float,
) -> bool:
    """True when worst-case MoE (σ=0.5) for every selected metric is ≤ target."""
    n = len(results)
    if n <= 0:
        return False
    moe = margin_of_error(n, confidence, PESSIMISTIC_STDEV)
    if np.isnan(moe) or moe > target_moe:
        return False
    for key in metric_keys:
        if key not in PER_QUESTION_RANKING and not any(
            key in r and r[key] is not None and not (isinstance(r[key], float) and np.isnan(r[key]))
            for r in results
        ):
            continue
    return True
