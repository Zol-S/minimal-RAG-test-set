"""Invoke an external RAG agent over HTTP."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .config import AgentConfig
from .data_prep import chunk_to_text, tokenize


@dataclass
class AgentResponse:
    """Structured result returned by the agent."""

    answer: str = ""
    contexts: List[str] = field(default_factory=list)
    # Full chunk objects when the agent returns structured chunks
    chunks: List[Dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None
    # Optional extra fields the agent may return (llm_calls, tokens, …)
    extra: Dict[str, Any] = field(default_factory=dict)


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _to_float(value: Any) -> Optional[float]:
    """float(value), or None when missing / not numeric."""
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def process_steps(
    steps: List[Dict[str, Any]],
    *,
    total_latency_s: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Aggregate timing, retrieval and behavioural statistics from an agent `steps` list.

    Recognised step types: ``llm``, ``tool_call`` / ``tool_response`` (retrieval) and
    ``final_answer``.
    """
    steps = steps or []

    llm_time_ms = 0.0
    llm_calls = 0
    retrieval_time_ms = 0.0
    retrieval_calls = 0
    retrieved_chunks_count = 0
    sum_all_ms = 0.0

    tool_selection_pattern: List[Dict[str, Any]] = []
    search_queries: List[str] = []
    retrieved_chunks: List[Any] = []
    final_answer_text = ""
    has_retrieval = False
    retrieval_before_answer = False
    seen_final = False

    # for recovery / retry detection
    previous_query = None
    recovery_retry_count = 0

    for step in steps:
        lat = float(step.get("latency_ms") or 0.0)
        sum_all_ms += lat
        stype = step.get("type")

        if stype == "llm":
            llm_calls += 1
            llm_time_ms += lat

        elif stype in ("tool_call", "tool_response"):
            retrieval_calls += 1
            retrieval_time_ms += lat
            has_retrieval = True
            if not seen_final:
                retrieval_before_answer = True

            if step.get("result_count") is not None:
                retrieved_chunks_count += int(step["result_count"])
            else:
                retrieved_chunks_count += len(step.get("chunks") or [])

            retrieved_chunks.append(step.get("chunks") or [])

            # Tool selection pattern (only for actual tool_call steps)
            if stype == "tool_call":
                name = step.get("name") or ""
                args = step.get("args") or {}
                tool_selection_pattern.append({"name": name, "args": args})

                query = str(args.get("query") or args.get("q") or "").strip()
                if query:
                    search_queries.append(query)
                    # simple retry detection: identical or near-identical consecutive queries
                    if previous_query is not None and (
                        previous_query == query
                        or _jaccard(tokenize(previous_query), tokenize(query)) >= 0.85
                    ):
                        recovery_retry_count += 1
                    previous_query = query

        elif stype == "final_answer":
            seen_final = True
            final_answer_text = str(step.get("text") or "")

    # ---------- derived metrics ----------
    if total_latency_s is not None:
        total_elapsed_s = float(total_latency_s)
    else:
        total_elapsed_s = round(sum_all_ms / 1000.0, 3)

    # Answer source
    if has_retrieval and retrieval_before_answer:
        answer_source = "retrieval"
    elif has_retrieval:
        answer_source = "retrieval_after_answer"  # unusual ordering
    else:
        answer_source = "parametric"  # no tool call observed

    # Search query quality signals
    query_lengths = [len(tokenize(q)) for q in search_queries]
    unique_queries = list(dict.fromkeys(search_queries))  # preserve order
    avg_query_len = round(sum(query_lengths) / len(query_lengths), 2) if query_lengths else 0.0

    query_quality = {
        "n_queries": len(search_queries),
        "n_unique_queries": len(unique_queries),
        "avg_query_tokens": avg_query_len,
        "exact_repeat_count": len(search_queries) - len(unique_queries),
        "queries": search_queries,
    }

    # Query diversity (average pairwise Jaccard distance = 1 - similarity)
    diversity = None
    if len(search_queries) >= 2:
        toks = [tokenize(q) for q in search_queries]
        sims = [
            _jaccard(toks[i], toks[j])
            for i in range(len(toks))
            for j in range(i + 1, len(toks))
        ]
        diversity = round(1.0 - sum(sims) / len(sims), 3)  # 0 = identical, 1 = completely different
    elif len(search_queries) == 1:
        diversity = 0.0  # only one query → no diversity

    chunks_per_retrieval = (
        round(retrieved_chunks_count / retrieval_calls, 2) if retrieval_calls else 0.0
    )

    # Unique chunk count (by text content)
    all_chunks = [c for chunk_list in retrieved_chunks for c in chunk_list]
    unique_chunk_count = len({t for t in (chunk_to_text(c) for c in all_chunks) if t})

    # early_exit: at most one retrieval call; multi_hop: two or more
    early_exit_vs_multi_hop = "early_exit" if retrieval_calls <= 1 else "multi_hop"

    # Success rate of steps (fraction without an error / explicit failure flag)
    step_successes = sum(
        1 for step in steps if not step.get("error") and step.get("success") is not False
    )
    step_success_rate = round(step_successes / len(steps), 3) if steps else None

    return {
        "total_elapsed_s": total_elapsed_s,
        "llm_time_s": round(llm_time_ms / 1000.0, 3),
        "llm_calls": llm_calls,
        "retrieval_time_s": round(retrieval_time_ms / 1000.0, 3),
        "retrieval_calls": retrieval_calls,
        "retrieved_chunk_count": retrieved_chunks_count,
        "chunks_per_retrieval": chunks_per_retrieval,
        "unique_chunk_count": unique_chunk_count,
        "retrieved_chunks": all_chunks,
        "tool_selection_pattern": tool_selection_pattern,
        "search_query_quality": query_quality,
        "plan_length": len(steps),
        "answer_source": answer_source,
        "recovery_retry_count": recovery_retry_count,
        "query_diversity": diversity,
        "early_exit_vs_multi_hop": early_exit_vs_multi_hop,
        "step_success_rate": step_success_rate,
        "answer": final_answer_text,
    }


def _flatten_steps_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten process_steps output into CSV-friendly scalar / JSON columns.

    The step-derived ``answer`` is deliberately not exported: ``answer`` is the gold
    answer column of the results CSV.
    """
    flat: Dict[str, Any] = {
        key: metrics[key]
        for key in (
            "total_elapsed_s",
            "llm_time_s",
            "llm_calls",
            "retrieval_time_s",
            "retrieval_calls",
            "retrieved_chunk_count",
            "chunks_per_retrieval",
            "unique_chunk_count",
            "plan_length",
            "answer_source",
            "recovery_retry_count",
            "query_diversity",
            "early_exit_vs_multi_hop",
            "step_success_rate",
        )
        if key in metrics
    }

    qq = metrics.get("search_query_quality") or {}
    for key in ("n_queries", "n_unique_queries", "avg_query_tokens", "exact_repeat_count"):
        if key in qq:
            flat[key] = qq[key]
    # Keep the raw list of queries as JSON for later inspection
    if "queries" in qq:
        flat["search_queries"] = json.dumps(qq["queries"], ensure_ascii=False)

    if metrics.get("tool_selection_pattern") is not None:
        flat["tool_selection_pattern"] = json.dumps(
            metrics["tool_selection_pattern"], ensure_ascii=False
        )

    # Full retrieved chunk texts as JSON (can be large; still useful for debugging)
    if metrics.get("retrieved_chunks") is not None:
        flat["retrieved_chunks"] = json.dumps(metrics["retrieved_chunks"], ensure_ascii=False)

    return flat


class AgentRunner:
    """
    Call the agent defined in agent.yaml: POST JSON ``{question_field: question, ...}``
    to ``url``. Expected response (example)::

        {
          "agent": "basic",
          "answer": "...",
          "chunks": [
            {"chunk_id": 7032, "title": "...", "score": 0.267, "text": "..."},
            ...
          ],
          "llm_calls": 2,
          "input_tokens": 762,
          "output_tokens": 29,
          "latency_s": 18.91
        }

    When the response also contains a ``steps`` list, additional behavioural metrics
    (tool selection, query quality, recovery retries, plan length, …) are computed and
    placed in ``extra``.
    """

    def __init__(self, config: AgentConfig):
        self.config = config

    def invoke(self, question: str) -> AgentResponse:
        cfg = self.config
        if not cfg.url:
            return AgentResponse(
                success=False,
                error="agent.url is not configured in agent.yaml",
            )
        if urlparse(cfg.url).scheme not in ("http", "https"):
            return AgentResponse(
                success=False,
                error=f"agent.url must be an http(s) URL, got {cfg.url!r}",
            )

        body: Dict[str, Any] = dict(cfg.request_body)
        body[cfg.question_field] = question
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **cfg.headers,
        }
        req = Request(
            cfg.url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method=(cfg.method or "POST").upper(),
        )

        t0 = time.perf_counter()

        def failure(error: str) -> AgentResponse:
            return AgentResponse(
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                success=False,
                error=error,
            )

        try:
            with urlopen(req, timeout=cfg.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except HTTPError as exc:  # raised by urllib for every status >= 400
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                err_body = str(exc)
            return failure(f"HTTP {exc.code}: {err_body[:500]}")
        except URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                return failure(f"Agent timed out after {cfg.timeout_s}s")
            return failure(f"Connection error: {exc.reason}")
        except TimeoutError:
            return failure(f"Agent timed out after {cfg.timeout_s}s")
        except Exception as exc:
            return failure(str(exc))

        latency = (time.perf_counter() - t0) * 1000.0
        return self._parse_json_payload(raw, latency)

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_json_payload(self, raw: str, latency: float) -> AgentResponse:
        """Parse the HTTP / JSON agent response into AgentResponse."""
        cfg = self.config
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError) as exc:
            if cfg.plain_text_fallback and raw.strip():
                return AgentResponse(answer=raw.strip(), latency_ms=latency)
            return AgentResponse(
                latency_ms=latency,
                success=False,
                error=f"Invalid JSON from agent: {exc}",
            )

        if not isinstance(data, dict):
            return AgentResponse(
                latency_ms=latency,
                success=False,
                error="Agent JSON root is not an object",
            )

        answer = str(data.get(cfg.answer_key, "") or "")

        chunks_raw = data.get(cfg.contexts_key)
        if chunks_raw is None and cfg.contexts_key_fallback:
            chunks_raw = data.get(cfg.contexts_key_fallback)

        contexts: List[str] = []
        chunks: List[Dict[str, Any]] = []
        if isinstance(chunks_raw, list):
            for c in chunks_raw:
                if isinstance(c, dict):
                    chunks.append(c)
                text = chunk_to_text(c) if isinstance(c, (str, dict)) else ""
                if text:
                    contexts.append(text)

        consumed = {cfg.answer_key, cfg.contexts_key, cfg.contexts_key_fallback, "steps"}
        extra = {k: v for k, v in data.items() if k not in consumed}

        # latency_s reported by the agent replaces the wall-clock measurement
        agent_latency_s = _to_float(data.get("latency_s"))
        if agent_latency_s is not None:
            latency = agent_latency_s * 1000.0

        # ---------- steps-derived behavioural metrics ----------
        steps = data.get("steps")
        if isinstance(steps, list) and steps:
            total_latency_s = _to_float(data.get("latency"))
            if total_latency_s is None:
                total_latency_s = agent_latency_s
            try:
                step_metrics = process_steps(steps, total_latency_s=total_latency_s)
            except Exception as exc:
                # Malformed steps must not break the main response path.
                extra["steps_error"] = f"{type(exc).__name__}: {exc}"
            else:
                for k, v in _flatten_steps_metrics(step_metrics).items():
                    extra.setdefault(k, v)

                if not answer:
                    answer = step_metrics.get("answer") or ""

                # Recover contexts from steps when top-level chunks were empty
                if not contexts:
                    recovered = step_metrics.get("retrieved_chunks") or []
                    contexts = [t for t in (chunk_to_text(c) for c in recovered) if t]
                    if contexts and not chunks:
                        chunks = [
                            c if isinstance(c, dict) else {"text": c}
                            for c in recovered
                            if chunk_to_text(c)
                        ]

        return AgentResponse(
            answer=answer,
            contexts=contexts,
            chunks=chunks,
            latency_ms=latency,
            success=True,
            extra=extra,
        )
