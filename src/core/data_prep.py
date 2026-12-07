"""Data preparation helpers shared by evaluation pipelines."""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List

import pandas as pd

# Keys under which agents commonly return the text of a retrieved chunk.
_TEXT_KEYS = ("text", "content", "page_content", "document", "body", "chunk")


def cell_text(value: Any) -> str:
    """Return a string for a CSV cell, mapping NaN / None / NA to ''.

    ``str(float('nan'))`` is ``'nan'``, which would otherwise be sent to the agent
    and the metrics as if it were real text.
    """
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, float) and value != value:
        return ""
    return str(value)


def tokenize(text: str) -> List[str]:
    """Lower-cased word tokens."""
    return re.findall(r"\w+", (text or "").lower())


def chunk_to_text(chunk: Any) -> str:
    """Primary text of a chunk object (dict) or plain string."""
    if isinstance(chunk, str):
        return chunk.strip()
    if not isinstance(chunk, dict):
        return str(chunk).strip() if chunk is not None else ""
    for key in _TEXT_KEYS:
        val = chunk.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def chunk_score(chunk: Any) -> float:
    """Retrieval score of a chunk; 0.0 when missing, None, NaN or not numeric."""
    if not isinstance(chunk, dict):
        return 0.0
    try:
        score = float(chunk.get("score"))
    except (TypeError, ValueError):
        return 0.0
    return score if score == score else 0.0


def parse_generation_chunks(raw: Any) -> List[Dict[str, Any]]:
    """Parse a ``generation_chunks`` cell into a list of chunk dicts.

    Accepts a list, a JSON string or a Python-repr string (what ``DataFrame.to_csv``
    writes for a list of dicts). Plain-string items become ``{"text": ...}``.
    Unparseable input yields ``[]``.
    """
    if isinstance(raw, (list, tuple)):
        items: Any = list(raw)
    else:
        s = cell_text(raw).strip()
        if not s or s.lower() in ("nan", "none", "[]"):
            return []
        items = None
        # JSON first: a quote-swapping fallback would corrupt apostrophes in the text.
        for loader in (json.loads, ast.literal_eval):
            try:
                items = loader(s)
                break
            except Exception:
                continue
        if not isinstance(items, list):
            return []
    return [
        c if isinstance(c, dict) else {"text": c}
        for c in items
        if isinstance(c, (dict, str))
    ]


def extract_contexts(chunks: List[Dict[str, Any]]) -> List[str]:
    """Return ordered list of context texts (highest score first, stable on ties)."""
    ordered = sorted(chunks or [], key=lambda c: -chunk_score(c))
    return [text for text in (chunk_to_text(c) for c in ordered) if text]


def token_overlap_ratio(a: str, b: str) -> float:
    """Simple Jaccard-like overlap on lower-cased word tokens."""
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def is_relevant_chunk(
    chunk_text: str,
    gold_context: str,
    gold_answer: str,
    threshold: float = 0.25,
) -> bool:
    """Heuristic relevance: high token overlap with gold context or answer."""
    if not chunk_text:
        return False
    o1 = token_overlap_ratio(chunk_text, gold_context or "")
    o2 = token_overlap_ratio(chunk_text, gold_answer or "")
    return max(o1, o2) >= threshold
