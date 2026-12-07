"""On-the-fly evaluator: call agent then score enabled metrics per row."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from .agent_runner import AgentResponse, AgentRunner
from .config import LEXICAL_METRIC_NAMES, EvaluationConfig, load_llm_config
from .data_prep import (
    cell_text,
    extract_contexts,
    is_relevant_chunk,
    parse_generation_chunks,
)
from .metrics import (
    HAS_OPENAI,
    HAS_RAGAS,
    LEXICAL_FUNCTIONS,
    MetricResult,
    RagasMetricRunner,
    RankingMetrics,
    timed_lexical,
)

# Agent telemetry promoted to the front of the extra columns.
_TELEMETRY_KEYS = ("agent", "llm_calls", "input_tokens", "output_tokens", "latency_s", "model")
# Input columns copied through to the output.
_PASSTHROUGH_COLUMNS = ("type", "source", "chapter")

ProgressCallback = Callable[[int, int, "RowEvaluation", float], None]


@dataclass
class RowEvaluation:
    """All metric results for a single question/answer pair."""

    question: str
    reference: str
    generation_answer: str
    contexts: List[str]
    agent_latency_ms: float = 0.0
    agent_success: bool = True
    agent_error: Optional[str] = None
    metrics: Dict[str, MetricResult] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)
    # Gold context (input ``chunks`` column) used as ground truth for ranking metrics
    gold_context: str = ""
    # Structured retrieved chunks (dicts with chunk_id / score / text)
    chunks: List[Dict[str, Any]] = field(default_factory=list)

    def to_flat_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "question": self.question,
            "answer": self.reference,
            "generation_answer": self.generation_answer,
            "agent_latency_ms": self.agent_latency_ms,
            "agent_success": self.agent_success,
            "agent_error": self.agent_error,
            "n_contexts": len(self.contexts),
        }
        # Extras never overwrite the core columns (e.g. the gold ``answer``).
        for k, v in self.extra.items():
            d.setdefault(k, v)
        if self.chunks:
            d["generation_chunks"] = self.chunks
        for name, mr in self.metrics.items():
            d[name] = mr.value
            d[f"{name}_latency_ms"] = mr.latency_ms
            d[f"{name}_input_tokens"] = mr.input_tokens
            d[f"{name}_output_tokens"] = mr.output_tokens
            d[f"{name}_confidence"] = mr.confidence
            d[f"{name}_margin_of_error"] = mr.margin_of_error
            if mr.error:
                d[f"{name}_error"] = mr.error
        return d


def _is_llm_metric(name: str) -> bool:
    return name not in LEXICAL_METRIC_NAMES and not name.startswith("corpus_")


class OnTheFlyEvaluator:
    """
    Loop over questions, invoke the agent, evaluate enabled metrics, and
    optionally push live progress via a callback.

    After ``evaluate_dataframe`` returns, ``interrupted`` tells whether the run was
    stopped by Ctrl+C; the returned frame then holds the rows finished so far.
    """

    def __init__(
        self,
        agent: Optional[AgentRunner],
        eval_config: EvaluationConfig,
        progress_callback: Optional[ProgressCallback] = None,
    ):
        self.agent = agent
        self.cfg = eval_config
        self.progress_callback = progress_callback
        self.interrupted = False
        self._ragas: Optional[RagasMetricRunner] = None
        self._ranking = RankingMetrics(
            k_values=eval_config.k_values,
            relevance_threshold=eval_config.relevance_threshold,
        )

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _ensure_ragas(self) -> Optional[RagasMetricRunner]:
        """Create the Ragas runner once. Raises if LLM metrics lack credentials."""
        if self._ragas is not None:
            return self._ragas
        if not self.cfg.use_llm:
            return None

        enabled = {k: v for k, v in self.cfg.metrics.items() if v and _is_llm_metric(k)}
        if not enabled:
            return None
        if not (HAS_RAGAS and HAS_OPENAI):
            print(
                "[warn] LLM metrics are enabled but ragas / openai are not installed; "
                "skipping them.",
                file=sys.stderr,
            )
            return None

        # Credentials / model come from EvaluationConfig (resolved from llm.yaml)
        api_key = self.cfg.llm_api_key
        base_url = self.cfg.llm_base_url
        model = self.cfg.llm_model or "gpt-4o"

        # Fallback: load llm.yaml now if from_yaml did not resolve it
        if self.cfg.llm_config_path and not api_key:
            resolved = load_llm_config(self.cfg.llm_config_path, self.cfg.llm_entry)
            api_key = resolved.get("api_key") or api_key
            base_url = resolved.get("base_url") or base_url
            model = resolved.get("model") or model

        if not api_key and not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError(
                "LLM metrics are enabled but no API key was found. "
                "Set llm.config_path and llm.entry in evaluation.yaml to point "
                "at an entry in configs/llm.yaml that contains api_key, "
                "or export OPENAI_API_KEY."
            )

        self._ragas = RagasMetricRunner(
            model_name=model,
            embedding_model=self.cfg.embedding_model,
            enabled_metrics=enabled,
            api_key=api_key,
            base_url=base_url,
        )
        return self._ragas

    def evaluate_lexical(self, pred: str, ref: str) -> Dict[str, MetricResult]:
        return {
            name: timed_lexical(fn, pred, ref)
            for name, fn in LEXICAL_FUNCTIONS.items()
            if self.cfg.is_enabled(name)
        }

    # ------------------------------------------------------------------
    # Single row
    # ------------------------------------------------------------------

    async def evaluate_row_async(
        self,
        question: str,
        reference: str = "",
        precomputed_answer: Optional[str] = None,
        precomputed_contexts: Optional[List[str]] = None,
        extra: Optional[Dict[str, Any]] = None,
        gold_context: str = "",
        precomputed_chunks: Optional[List[Dict[str, Any]]] = None,
    ) -> RowEvaluation:
        """Call the agent (unless an answer is already provided) then score."""
        agent_extra: Dict[str, Any] = {}
        if precomputed_answer is not None:
            answer = precomputed_answer
            contexts = list(precomputed_contexts or [])
            chunks = list(precomputed_chunks or [])
            agent_lat, success, error = 0.0, True, None
        else:
            if self.agent is None:
                raise RuntimeError("No agent configured; pass call_agent=False.")
            # The agent client is blocking; keep the event loop responsive.
            resp: AgentResponse = await asyncio.to_thread(self.agent.invoke, question)
            answer = resp.answer
            contexts = resp.contexts
            chunks = list(resp.chunks or [])
            agent_lat, success, error = resp.latency_ms, resp.success, resp.error
            agent_extra = dict(resp.extra or {})

        # Order: input columns, known telemetry, remaining agent fields.
        merged_extra = dict(extra or {})
        for key in _TELEMETRY_KEYS:
            if key in agent_extra:
                merged_extra.setdefault(key, agent_extra[key])
        for k, v in agent_extra.items():
            merged_extra.setdefault(k, v)

        row = RowEvaluation(
            question=question,
            reference=reference,
            generation_answer=answer,
            contexts=contexts,
            agent_latency_ms=agent_lat,
            agent_success=success,
            agent_error=error,
            extra=merged_extra,
            gold_context=gold_context,
            chunks=chunks,
        )

        # A failed agent call has no answer to judge: leave its metrics empty
        # rather than scoring "" against the reference.
        if not success:
            return row

        row.metrics.update(self.evaluate_lexical(answer, reference))

        ragas = self._ensure_ragas()
        if ragas is not None:
            row.metrics.update(
                await ragas.score_row(
                    question=question,
                    response=answer,
                    reference=reference,
                    contexts=contexts,
                )
            )
        return row

    # ------------------------------------------------------------------
    # Dataframe
    # ------------------------------------------------------------------

    async def _evaluate_rows(
        self,
        df: pd.DataFrame,
        question_col: str,
        answer_col: str,
        call_agent: bool,
        results: List[RowEvaluation],
    ) -> None:
        """Evaluate rows in order, appending to ``results`` as each one finishes."""
        n = len(df)
        t_start = time.perf_counter()

        for _, row in df.iterrows():
            question = cell_text(row.get(question_col))
            reference = cell_text(row.get(answer_col))
            gold_context = cell_text(row.get("chunks"))
            extra = {
                k: row[k]
                for k in _PASSTHROUGH_COLUMNS
                if k in row.index and pd.notna(row[k])
            }

            if call_agent:
                ev = await self.evaluate_row_async(
                    question,
                    reference,
                    extra=extra,
                    gold_context=gold_context,
                )
            else:
                chunks = parse_generation_chunks(row.get("generation_chunks"))
                ev = await self.evaluate_row_async(
                    question,
                    reference,
                    precomputed_answer=cell_text(row.get("generation_answer")),
                    precomputed_contexts=extract_contexts(chunks),
                    precomputed_chunks=chunks,
                    extra=extra,
                    gold_context=gold_context,
                )

            results.append(ev)
            if self.progress_callback:
                self.progress_callback(
                    len(results), n, ev, time.perf_counter() - t_start
                )

    def _add_corpus_ranking(self, results: List[RowEvaluation]) -> None:
        """Corpus-level ranking metrics; the same value is attached to every row."""
        if not (self.cfg.use_ranking and results):
            return
        names = [
            n for n in self._ranking.metric_names if self.cfg.is_enabled(f"corpus_{n}")
        ]
        if not names:
            return

        rows = []
        for ev in results:
            # Prefer structured chunks from the agent (real scores / ids)
            chunks = ev.chunks or [
                {"text": c, "score": 1.0, "chunk_id": str(i)}
                for i, c in enumerate(ev.contexts)
            ]
            rows.append(
                {
                    "answer": ev.reference,
                    "chunks": ev.gold_context,
                    "generation_chunks": chunks,
                }
            )
        ranking = self._ranking.compute(rows, is_relevant_chunk)
        for ev in results:
            for name in names:
                ev.metrics[f"corpus_{name}"] = ranking[name]

    def _prepare(self, df: pd.DataFrame, call_agent: bool, limit: Optional[int]) -> pd.DataFrame:
        if limit is not None:
            df = df.head(limit)
        if call_agent and self.agent is None:
            raise RuntimeError("call_agent=True requires an agent.")
        self.interrupted = False
        self._ensure_ragas()  # fail fast on missing credentials
        return df

    def _finish(self, results: List[RowEvaluation]) -> pd.DataFrame:
        self._ragas = None  # its async client is bound to the finished event loop
        self._add_corpus_ranking(results)
        return pd.DataFrame([r.to_flat_dict() for r in results])

    def evaluate_dataframe(
        self,
        df: pd.DataFrame,
        question_col: str = "question",
        answer_col: str = "answer",
        call_agent: bool = True,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Evaluate every row. If call_agent=True the agent is invoked per row;
        otherwise existing generation_answer / generation_chunks columns are used.

        Ctrl+C stops the run cleanly: ``self.interrupted`` is set and the rows finished
        so far are returned. Must not be called from a running event loop; use
        ``evaluate_dataframe_async`` there.
        """
        df = self._prepare(df, call_agent, limit)
        results: List[RowEvaluation] = []
        try:
            asyncio.run(
                self._evaluate_rows(df, question_col, answer_col, call_agent, results)
            )
        except KeyboardInterrupt:
            self.interrupted = True
            print(
                f"[warn] Interrupted after {len(results)} of {len(df)} rows.",
                file=sys.stderr,
            )
        return self._finish(results)

    async def evaluate_dataframe_async(
        self,
        df: pd.DataFrame,
        question_col: str = "question",
        answer_col: str = "answer",
        call_agent: bool = True,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """Async variant for callers that already run an event loop (e.g. notebooks)."""
        df = self._prepare(df, call_agent, limit)
        results: List[RowEvaluation] = []
        await self._evaluate_rows(df, question_col, answer_col, call_agent, results)
        return self._finish(results)
