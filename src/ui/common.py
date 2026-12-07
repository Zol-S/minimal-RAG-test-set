"""Helpers shared by the two Streamlit dashboards (pandas / numpy only)."""

from __future__ import annotations

from statistics import NormalDist
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Metric groupings (column name -> display label)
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
    "ragas_bleu": "RAGAS BLEU",
    "ragas_chrf": "RAGAS CHRF",
    "ragas_rouge": "RAGAS ROUGE",
}

END_TO_END_METRICS = {
    "noise_sensitivity": "Noise Sensitivity (impact of irrelevant context)",
    "response_relevancy": "Response Relevancy",
    "nonllm_string_similarity": "Semantic / String Similarity",
}

# Metrics where *lower* is better → inverted for the health score
INVERT_FOR_HEALTH = {"noise_sensitivity"}

# z-scores for two-sided normal confidence intervals
CONFIDENCE_Z: Dict[float, float] = {
    0.80: 1.28155,
    0.90: 1.64485,
    0.95: 1.95996,
    0.98: 2.32635,
    0.99: 2.57583,
}

# Most pessimistic standard deviation for scores bounded in [0, 1]
PESSIMISTIC_STDEV = 0.5


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _z(confidence: float) -> float:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1 (exclusive)")
    z = CONFIDENCE_Z.get(confidence)
    return z if z is not None else NormalDist().inv_cdf(0.5 + confidence / 2.0)


def margin_of_error(
    n: int | float, confidence: float = 0.95, std: float = PESSIMISTIC_STDEV
) -> float:
    """MoE = z * std / sqrt(n); NaN when n <= 0. The default std is the worst case."""
    if std < 0:
        raise ValueError("std must be non-negative")
    if n <= 0:
        return float("nan")
    return float(_z(confidence) * std / np.sqrt(n))


def margin_of_error_observed(
    n: int, confidence: float, std: Optional[float], fallback_std: float = PESSIMISTIC_STDEV
) -> float:
    """Like margin_of_error, but std falls back to the worst case when zero / NaN / None."""
    sigma = fallback_std if (std is None or np.isnan(std) or std == 0) else float(std)
    return margin_of_error(n, confidence, sigma)


def health_score(df: pd.DataFrame, metrics: List[str]) -> float:
    """Mean of the available metrics (after inversion); NaN if nothing is usable."""
    vals = []
    for m in metrics:
        if m not in df.columns:
            continue
        s = df[m].dropna()
        if s.empty:
            continue
        mean_val = float(s.mean())
        vals.append(1.0 - mean_val if m in INVERT_FOR_HEALTH else mean_val)
    return float(np.mean(vals)) if vals else float("nan")


def health_color(score: float) -> str:
    if np.isnan(score):
        return "#95a5a6"
    if score >= 0.75:
        return "#27ae60"
    if score >= 0.50:
        return "#f39c12"
    return "#e74c3c"


# ---------------------------------------------------------------------------
# Column helpers
# ---------------------------------------------------------------------------
def numeric(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def available_metrics(df: pd.DataFrame, mapping: dict) -> List[str]:
    """Metrics of ``mapping`` that exist in ``df`` and have at least one value."""
    return [m for m in mapping if m in df.columns and df[m].notna().any()]


def resolve_col(df: pd.DataFrame, *candidates: str) -> Optional[str]:
    """First candidate column that exists and has at least one numeric value."""
    for c in candidates:
        if c in df.columns and numeric(df, c).notna().any():
            return c
    return None


def metric_latency_ms(df: pd.DataFrame) -> Optional[pd.Series]:
    """Per-row total of the ``<metric>_latency_ms`` columns (agent latency excluded)."""
    cols = [
        c for c in df.columns if c.endswith("_latency_ms") and c != "agent_latency_ms"
    ]
    if not cols:
        return None
    vals = df[cols].apply(pd.to_numeric, errors="coerce")
    if not vals.notna().any().any():
        return None
    return vals.sum(axis=1, min_count=1)


def agent_metric_columns(df: pd.DataFrame) -> Dict[str, str]:
    """Display label -> column, accepting notebook and visualizer column names."""
    mapping: Dict[str, str] = {}
    for label, candidates in (
        ("Agent latency", ("agent_latency_ms", "generation_latency_s")),
        ("LLM calls", ("llm_calls", "generation_llm_calls")),
        ("Input tokens", ("input_tokens", "generation_input_tokens", "input_token_count")),
        ("Output tokens", ("output_tokens", "generation_output_tokens", "output_token_count")),
    ):
        col = resolve_col(df, *candidates)
        if col:
            mapping[label] = col
    return mapping


def chunk_count(value: Any) -> float:
    """Number of chunks in a ``generation_chunks`` cell (list or its string form); NaN if unparseable."""
    import ast

    if isinstance(value, (list, tuple)):
        return float(len(value))
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return float("nan")
        return float(len(parsed)) if isinstance(parsed, (list, tuple)) else float("nan")
    return float("nan")
