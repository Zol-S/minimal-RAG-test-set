"""Invoke an external RAG agent via HTTP (or legacy CLI entrypoint)."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import AgentConfig


@dataclass
class AgentResponse:
    """Structured result returned by the agent."""

    answer: str = ""
    contexts: List[str] = field(default_factory=list)
    # Full chunk objects when the agent returns structured chunks
    chunks: List[Dict[str, Any]] = field(default_factory=list)
    raw_stdout: str = ""
    raw_stderr: str = ""
    latency_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None
    # Optional extra fields the agent may return (llm_calls, tokens, …)
    extra: Dict[str, Any] = field(default_factory=dict)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", (text or "").lower())


def _jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _chunk_text(c: Any) -> str:
    """Extract the primary text from a chunk object or string."""
    if isinstance(c, str):
        return c.strip()
    if not isinstance(c, dict):
        return str(c).strip() if c is not None else ""
    for key in ("text", "content", "page_content", "document", "body", "chunk"):
        val = c.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def process_steps(
    steps: List[Dict[str, Any]],
    *,
    question: Optional[str] = None,
    total_latency_s: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Aggregate timing, retrieval and behavioural statistics from an agent `steps` list.

    Returns a dict containing both the original core metrics and the additional
    ones requested below.
    """
    # ---------- accumulators ----------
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

    for step in steps or []:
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
                chunks = step.get("chunks") or []
                retrieved_chunks_count += len(chunks)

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
                    if previous_query is not None:
                        toks_prev = _tokenize(previous_query)
                        toks_curr = _tokenize(query)
                        if previous_query == query or _jaccard(toks_prev, toks_curr) >= 0.85:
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

    # Plan length = number of steps before (and including) the final answer,
    # or simply total steps if no final_answer step exists.
    plan_length = len(steps or [])

    # Answer source
    if has_retrieval and retrieval_before_answer:
        answer_source = "retrieval"
    elif has_retrieval:
        answer_source = "retrieval_after_answer"  # unusual ordering
    else:
        answer_source = "parametric"  # no tool call observed

    # Search query quality signals
    query_lengths = [len(_tokenize(q)) for q in search_queries]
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
        sims = []
        toks = [_tokenize(q) for q in search_queries]
        for i in range(len(toks)):
            for j in range(i + 1, len(toks)):
                sims.append(_jaccard(toks[i], toks[j]))
        avg_sim = sum(sims) / len(sims)
        diversity = round(1.0 - avg_sim, 3)  # 0 = identical, 1 = completely different
    elif len(search_queries) == 1:
        diversity = 0.0  # only one query → no diversity

    # Chunks per retrieval (average)
    chunks_per_retrieval = (
        round(retrieved_chunks_count / retrieval_calls, 2) if retrieval_calls else 0.0
    )

    # Unique chunk count (by normalised text content)
    all_chunk_texts: List[str] = []
    for ch_list in retrieved_chunks:
        for c in ch_list:
            text = _chunk_text(c)
            if text:
                all_chunk_texts.append(text)
    unique_chunk_count = len(set(all_chunk_texts))

    # Early exit vs multi-hop
    # early_exit: at most one retrieval call; multi_hop: two or more
    if retrieval_calls <= 1:
        early_exit_vs_multi_hop = "early_exit"
    else:
        early_exit_vs_multi_hop = "multi_hop"

    # Success rate of steps (fraction without an error / explicit failure flag)
    step_total = 0
    step_successes = 0
    for step in steps or []:
        step_total += 1
        has_error = bool(step.get("error"))
        explicit_fail = step.get("success") is False
        if not has_error and not explicit_fail:
            step_successes += 1
    step_success_rate = (
        round(step_successes / step_total, 3) if step_total else None
    )

    return {
        "total_elapsed_s": total_elapsed_s,
        "llm_time_s": round(llm_time_ms / 1000.0, 3),
        "llm_calls": llm_calls,
        "retrieval_time_s": round(retrieval_time_ms / 1000.0, 3),
        "retrieval_calls": retrieval_calls,
        "retrieved_chunk_count": retrieved_chunks_count,
        "chunks_per_retrieval": chunks_per_retrieval,
        "unique_chunk_count": unique_chunk_count,
        "retrieved_chunks": sum(retrieved_chunks, []),
        "tool_selection_pattern": tool_selection_pattern,
        "search_query_quality": query_quality,
        "plan_length": plan_length,
        "answer_source": answer_source,
        "recovery_retry_count": recovery_retry_count,
        "query_diversity": diversity,
        "early_exit_vs_multi_hop": early_exit_vs_multi_hop,
        "step_success_rate": step_success_rate,
        "answer": final_answer_text,
    }


def _flatten_steps_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten process_steps output into CSV-friendly scalar / JSON columns."""
    flat: Dict[str, Any] = {}

    # Direct scalars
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
        "answer",
    ):
        if key in metrics:
            flat[key] = metrics[key]

    # Nested query-quality scalars
    qq = metrics.get("search_query_quality") or {}
    if isinstance(qq, dict):
        for key in (
            "n_queries",
            "n_unique_queries",
            "avg_query_tokens",
            "exact_repeat_count",
        ):
            if key in qq:
                flat[key] = qq[key]
        # Keep the raw list of queries as JSON for later inspection
        if "queries" in qq:
            flat["search_queries"] = json.dumps(qq["queries"], ensure_ascii=False)

    # Tool-selection pattern as JSON
    tsp = metrics.get("tool_selection_pattern")
    if tsp is not None:
        flat["tool_selection_pattern"] = json.dumps(tsp, ensure_ascii=False)

    # Full retrieved chunk texts as JSON (can be large; still useful for debugging)
    rc = metrics.get("retrieved_chunks")
    if rc is not None:
        flat["retrieved_chunks"] = json.dumps(rc, ensure_ascii=False)

    return flat


class AgentRunner:
    """
    Call the agent defined in agent.yaml.

    Supported modes
    ---------------
    http  – POST JSON ``{question_field: question, ...}`` to ``url``.
            Expected response (example)::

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

            When the response also contains a ``steps`` list, additional
            behavioural metrics (tool selection, query quality, recovery
            retries, plan length, …) are computed and placed in ``extra``.

    cli   – legacy subprocess entrypoint (plain text or JSON on stdout).
    """

    def __init__(self, config: AgentConfig):
        self.config = config

    def invoke(self, question: str) -> AgentResponse:
        mode = (getattr(self.config, "mode", None) or "http").lower()
        if mode == "http":
            return self._invoke_http(question)
        return self._invoke_cli(question)

    # ------------------------------------------------------------------
    # HTTP
    # ------------------------------------------------------------------

    def _invoke_http(self, question: str) -> AgentResponse:
        cfg = self.config
        url = getattr(cfg, "url", None)
        if not url:
            return AgentResponse(
                success=False,
                error="agent.url is not configured in agent.yaml",
            )

        body: Dict[str, Any] = dict(getattr(cfg, "request_body", None) or {})
        body[getattr(cfg, "question_field", "question")] = question

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        extra_headers = getattr(cfg, "headers", None) or {}
        headers.update(extra_headers)

        payload = json.dumps(body).encode("utf-8")
        method = (getattr(cfg, "method", None) or "POST").upper()
        req = Request(url, data=payload, headers=headers, method=method)

        t0 = time.perf_counter()
        try:
            with urlopen(req, timeout=cfg.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                status = getattr(resp, "status", None) or resp.getcode()
            latency = (time.perf_counter() - t0) * 1000.0

            if status and int(status) >= 400:
                return AgentResponse(
                    raw_stdout=raw,
                    latency_ms=latency,
                    success=False,
                    error=f"HTTP {status}: {raw[:500]}",
                )

            return self._parse_json_payload(raw, latency, question=question)

        except HTTPError as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                err_body = str(exc)
            return AgentResponse(
                raw_stdout=err_body,
                latency_ms=latency,
                success=False,
                error=f"HTTP {exc.code}: {err_body[:500]}",
            )
        except URLError as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            return AgentResponse(
                latency_ms=latency,
                success=False,
                error=f"Connection error: {exc.reason}",
            )
        except TimeoutError:
            latency = (time.perf_counter() - t0) * 1000.0
            return AgentResponse(
                latency_ms=latency,
                success=False,
                error=f"Agent timed out after {cfg.timeout_s}s",
            )
        except Exception as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            return AgentResponse(
                latency_ms=latency,
                success=False,
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_json_payload(
        self, raw: str, latency: float, question: Optional[str] = None
    ) -> AgentResponse:
        """Parse the HTTP / JSON agent response into AgentResponse."""
        cfg = self.config
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError) as exc:
            if getattr(cfg, "plain_text_fallback", True) and raw.strip():
                return AgentResponse(
                    answer=raw.strip(),
                    raw_stdout=raw,
                    latency_ms=latency,
                    success=True,
                )
            return AgentResponse(
                raw_stdout=raw,
                latency_ms=latency,
                success=False,
                error=f"Invalid JSON from agent: {exc}",
            )

        if not isinstance(data, dict):
            return AgentResponse(
                raw_stdout=raw,
                latency_ms=latency,
                success=False,
                error="Agent JSON root is not an object",
            )

        answer_key = getattr(cfg, "answer_key", "answer")
        contexts_key = getattr(cfg, "contexts_key", "chunks")
        contexts_key_fallback = getattr(cfg, "contexts_key_fallback", "contexts")

        answer = str(data.get(answer_key, "") or "")

        chunks_raw = data.get(contexts_key)
        if chunks_raw is None and contexts_key_fallback:
            chunks_raw = data.get(contexts_key_fallback)

        contexts: List[str] = []
        chunks: List[Dict[str, Any]] = []

        if isinstance(chunks_raw, list):
            for c in chunks_raw:
                if isinstance(c, str):
                    if c.strip():
                        contexts.append(c.strip())
                elif isinstance(c, dict):
                    chunks.append(c)
                    text = _chunk_text(c)
                    if text:
                        contexts.append(text)

        known_extra = (
            "agent",
            "llm_calls",
            "input_tokens",
            "output_tokens",
            "latency_s",
            "model",
        )
        extra = {k: data[k] for k in known_extra if k in data}
        for k, v in data.items():
            if k in (answer_key, contexts_key, contexts_key_fallback, "steps"):
                continue
            if k not in extra:
                extra[k] = v

        if "latency_s" in data and data["latency_s"] is not None:
            try:
                latency = float(data["latency_s"]) * 1000.0
            except (TypeError, ValueError):
                pass

        # ---------- steps-derived behavioural metrics ----------
        steps = data.get("steps")
        if isinstance(steps, list) and steps:
            total_latency_s = None
            if "latency" in data and data["latency"] is not None:
                try:
                    total_latency_s = float(data["latency"])
                except (TypeError, ValueError):
                    pass
            elif "latency_s" in data and data["latency_s"] is not None:
                try:
                    total_latency_s = float(data["latency_s"])
                except (TypeError, ValueError):
                    pass

            try:
                step_metrics = process_steps(
                    steps,
                    question=question,
                    total_latency_s=total_latency_s,
                )
                flat = _flatten_steps_metrics(step_metrics)
                # Do not overwrite already-promoted known keys unless absent
                for k, v in flat.items():
                    if k not in extra:
                        extra[k] = v

                # Fallback: recover contexts from steps when top-level chunks were empty
                if not contexts:
                    recovered: List[str] = []
                    for c in step_metrics.get("retrieved_chunks") or []:
                        text = _chunk_text(c)
                        if text:
                            recovered.append(text)
                    if recovered:
                        contexts = recovered
                        # Also populate structured chunks when possible
                        if not chunks:
                            chunks = [
                                c if isinstance(c, dict) else {"text": c}
                                for c in (step_metrics.get("retrieved_chunks") or [])
                                if _chunk_text(c)
                            ]
            except Exception:
                # Never let metric extraction break the main response path
                pass

        return AgentResponse(
            answer=answer,
            contexts=contexts,
            chunks=chunks,
            raw_stdout=raw,
            latency_ms=latency,
            success=True,
            extra=extra,
        )

    def _parse_output(
        self, stdout: str, stderr: str, latency: float
    ) -> AgentResponse:
        """CLI path: try JSON first, then plain-text fallback."""
        cfg = self.config
        try:
            data = json.loads(stdout)
            if isinstance(data, dict):
                result = self._parse_json_payload(stdout, latency)
                result.raw_stderr = stderr
                return result
        except (json.JSONDecodeError, TypeError):
            pass

        if getattr(cfg, "plain_text_fallback", True) and stdout:
            return AgentResponse(
                answer=stdout,
                raw_stdout=stdout,
                raw_stderr=stderr,
                latency_ms=latency,
                success=True,
            )

        return AgentResponse(
            raw_stdout=stdout,
            raw_stderr=stderr,
            latency_ms=latency,
            success=False,
            error="Could not parse agent output",
        )

    # ------------------------------------------------------------------
    # CLI (legacy)
    # ------------------------------------------------------------------

    def _invoke_cli(self, question: str) -> AgentResponse:
        cfg = self.config
        cmd = getattr(cfg, "command", None)
        if not cmd:
            return AgentResponse(
                success=False,
                error="agent.command is not configured for CLI mode",
            )

        # Substitute {question} placeholder if present
        if isinstance(cmd, str):
            cmd = cmd.replace("{question}", shlex.quote(question))
            argv = shlex.split(cmd)
        else:
            argv = list(cmd)
            argv = [a.replace("{question}", question) for a in argv]

        env = os.environ.copy()
        extra_env = getattr(cfg, "env", None) or {}
        env.update({str(k): str(v) for k, v in extra_env.items()})

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=cfg.timeout_s,
                env=env,
            )
            latency = (time.perf_counter() - t0) * 1000.0
            return self._parse_output(proc.stdout or "", proc.stderr or "", latency)
        except subprocess.TimeoutExpired:
            latency = (time.perf_counter() - t0) * 1000.0
            return AgentResponse(
                latency_ms=latency,
                success=False,
                error=f"Agent timed out after {cfg.timeout_s}s",
            )
        except Exception as exc:
            latency = (time.perf_counter() - t0) * 1000.0
            return AgentResponse(
                latency_ms=latency,
                success=False,
                error=str(exc),
            )
