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

from core.config import EvaluationConfig, load_llm_config
from core.data_prep import chunk_score, chunk_to_text, is_relevant_chunk
from core.metrics import HAS_RANX, MetricResult
from core.question_generator import QuestionGenerator
from core.sampling_plan import TypePlan, build_plan, load_sd_priors
from generate_qa_set import (
    sample_cross_section,
    sample_multiple,
    sample_random,
    sample_stratified,
)
from ui.evaluator.constants import (
    DONE_ICON,
    ICONS,
    PER_QUESTION_RANKING,
    REQUIRED_COLUMNS,
    STAGE_CSS,
    STAGES,
)
from ui.common import PESSIMISTIC_STDEV, margin_of_error
from ui.evaluator.live_panels import NEGATIVE_MODE
from ui.evaluator.paths import PROJECT_ROOT, SD_PRIORS_CSV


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
        mark = DONE_ICON if i < active else ic
        parts.append(f'<div class="node {cls}"><i class="fa-solid fa-{mark}"></i><br>{s}</div>')
    placeholder.markdown(
        STAGE_CSS
        + '<div class="pipe">'
        + '<span class="arrow">→</span>'.join(parts)
        + "</div>",
        unsafe_allow_html=True,
    )


def probe_llm(eval_cfg_path: str) -> Tuple[str, str, float]:
    """Send "Hello" to the LLM selected in evaluation.yaml.

    Uses the same model, key and base URL as question generation. Unlike a run,
    a missing llm.yaml or entry raises here instead of falling back to a default
    model. Returns (model, reply, latency in ms).
    """
    cfg = EvaluationConfig.from_yaml(eval_cfg_path, base_dir=PROJECT_ROOT)
    if cfg.llm_config_path:
        load_llm_config(cfg.llm_config_path, cfg.llm_entry)
    generator = QuestionGenerator(
        model=cfg.llm_provider or cfg.llm_model or "gpt-4o",
        api_key=cfg.llm_api_key,
        api_base=cfg.llm_base_url,
        timeout=30.0,
        num_retries=0,
    )
    start = time.perf_counter()
    reply = generator.ping()
    return generator.model, reply, (time.perf_counter() - start) * 1000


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


def gold_chunk_texts(gold_context: str, gold_chunks: Optional[Sequence[Any]]) -> List[str]:
    """Gold chunks as a list of texts; falls back to the whole gold context."""
    if isinstance(gold_chunks, str):
        gold_chunks = [gold_chunks]
    texts = [chunk_to_text(g) for g in (gold_chunks or [])]
    texts = [t for t in texts if t]
    if not texts and gold_context:
        texts = [gold_context]
    return texts


def _ranked_relevance(
    gold_context: str,
    gold_answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    relevance_threshold: float,
    gold_chunks: Optional[Sequence[Any]],
) -> Tuple[Dict[str, float], Dict[str, int], int]:
    """Run scores, relevance judgements of the retrieved chunks and gold chunks found.

    A retrieved chunk is relevant when it overlaps with any gold chunk (or the
    gold answer). Returns ``(run, qrels, n_gold_found)``.
    """
    golds = gold_chunk_texts(gold_context, gold_chunks)
    found = set()
    qrels: Dict[str, int] = {}
    run: Dict[str, float] = {}
    for pos, c in enumerate(retrieved_chunks):
        cid = str(c.get("chunk_id", pos)) if isinstance(c, dict) else str(pos)
        score = chunk_score(c)
        run[cid] = max(score, run.get(cid, score))
        text = chunk_to_text(c)
        hit = False
        for gi, g in enumerate(golds):
            if is_relevant_chunk(text, g, gold_answer, threshold=relevance_threshold):
                found.add(gi)
                hit = True
        if not golds and is_relevant_chunk(text, "", gold_answer, threshold=relevance_threshold):
            hit = True
        if hit:
            qrels[cid] = 1
    return run, qrels, len(found) if golds else 0


def chunk_relevance_flags(
    gold_chunks: Optional[Sequence[Any]],
    gold_answer: str,
    retrieved_chunks: Sequence[Any],
    relevance_threshold: float = 0.25,
) -> List[bool]:
    """Per retrieved chunk (in the given order): does it overlap with a gold chunk
    or the gold answer? Same heuristic as the ranking metrics."""
    golds = gold_chunk_texts("", gold_chunks)
    flags = []
    for c in retrieved_chunks:
        text = chunk_to_text(c)
        targets = golds or [""]
        flags.append(
            any(
                is_relevant_chunk(text, g, gold_answer, threshold=relevance_threshold)
                for g in targets
            )
        )
    return flags


def first_relevant_rank(
    gold_context: str,
    gold_answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    relevance_threshold: float = 0.25,
    gold_chunks: Optional[Sequence[Any]] = None,
) -> Optional[int]:
    """1-based rank (by retrieval score, ties in retrieval order) of the first
    relevant retrieved chunk; 0 when nothing relevant was retrieved; None when
    no chunks were retrieved at all."""
    if not retrieved_chunks:
        return None
    run, qrels, _ = _ranked_relevance(
        gold_context, gold_answer, retrieved_chunks, relevance_threshold, gold_chunks
    )
    ordered = sorted(run.items(), key=lambda kv: -kv[1])  # stable → retrieval order on ties
    for rank, (cid, _) in enumerate(ordered, start=1):
        if cid in qrels:
            return rank
    return 0


def score_per_question_ranking(
    gold_context: str,
    gold_answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    k_values: Sequence[int] = (1, 3, 5, 10),
    relevance_threshold: float = 0.25,
    gold_chunks: Optional[Sequence[Any]] = None,
) -> Dict[str, MetricResult]:
    """
    Score ranking metrics for a *single* question.

    Relevance of each retrieved chunk is decided by ``is_relevant_chunk`` against
    every gold chunk. Gold chunks that were *not* retrieved are still counted as
    relevant documents, so the nDCG ideal ranking and the MAP denominator include
    them. When chunks were retrieved but none is relevant every metric is 0.0
    (a retrieval miss), not missing. Metrics are missing only when nothing was
    retrieved or ``ranx`` is unavailable.
    """
    names = ["mrr", "map"] + [f"ndcg@{k}" for k in k_values]
    if not HAS_RANX or not retrieved_chunks:
        return {n: MetricResult(value=None) for n in names}

    from ranx import Qrels, Run
    from ranx import evaluate as ranx_evaluate

    t0 = time.perf_counter()
    run, qrels, n_found = _ranked_relevance(
        gold_context, gold_answer, retrieved_chunks, relevance_threshold, gold_chunks
    )
    n_gold = len(gold_chunk_texts(gold_context, gold_chunks))
    latency = (time.perf_counter() - t0) * 1000.0
    per_metric_ms = latency / max(len(names), 1)

    if not run:
        return {n: MetricResult(latency_ms=per_metric_ms) for n in names}
    if not qrels:
        return {n: MetricResult(value=0.0, latency_ms=per_metric_ms) for n in names}

    # Gold chunks that were never retrieved: relevant, but absent from the run.
    for i in range(max(n_gold - n_found, 0)):
        qrels[f"__missed_gold_{i}"] = 1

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
                latency_ms=per_metric_ms,
            )
        return out
    except Exception as exc:
        return {n: MetricResult(latency_ms=per_metric_ms, error=str(exc)) for n in names}


def sampling_plan(
    types: Sequence[str],
    selected: Sequence[str],
    confidence: float,
    target_moe: float,
    strategy: str,
) -> List[TypePlan]:
    """Sample size per question type from the SD estimates in ``sd_priors.csv``.

    Unsupported questions have no relevant chunk, so they never get ranking scores.
    """
    return build_plan(
        types,
        selected,
        load_sd_priors(SD_PRIORS_CSV),
        confidence,
        target_moe,
        strategy,
        not_applicable={(NEGATIVE_MODE, m) for m in PER_QUESTION_RANKING},
    )


def all_metrics_meet_moe(
    results: List[Dict[str, Any]],
    metric_keys: Sequence[str],
    confidence: float,
    target_moe: float,
) -> bool:
    """Stop rule for all question types pooled: True when the worst-case MoE
    (σ=0.5) of every selected metric is ≤ target.

    Each metric's MoE uses its own sample size: the number of rows where it has
    a value (failed agent calls and errored metrics do not count). Metrics that
    have produced no value at all are ignored, but at least one must have.
    """
    if not results:
        return False
    checked = 0
    for key in metric_keys:
        n = 0
        for r in results:
            v = r.get(key)
            if v is None:
                continue
            try:
                if np.isnan(float(v)):
                    continue
            except (TypeError, ValueError):
                continue
            n += 1
        if n == 0:
            continue
        checked += 1
        moe = margin_of_error(n, confidence, PESSIMISTIC_STDEV)
        if np.isnan(moe) or moe > target_moe:
            return False
    return checked > 0
