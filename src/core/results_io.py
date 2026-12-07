"""Reading / writing evaluation result files (shared by the CLI and the live UI)."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .data_prep import cell_text

_METRIC_DETAIL_SUFFIXES = (
    "_latency_ms",
    "_input_tokens",
    "_output_tokens",
    "_confidence",
    "_margin_of_error",
    "_error",
)


def resolve_output_path(
    input_path: Path, output: Optional[Path] = None, *, as_dir: bool = False
) -> Path:
    """
    Resolve the output CSV path.

    - ``output`` is None → ``<input_stem>_evaluated.csv`` next to the input.
    - ``output`` is a directory (existing, trailing separator, no suffix, or
      ``as_dir=True``) → ``<dir>/<input name>``.
    - Otherwise ``output`` is used as the file path.

    Raises ValueError if the result would be the input file itself (it would be
    overwritten).
    """
    input_path = Path(input_path)
    if output is None:
        result = input_path.with_name(input_path.stem + "_evaluated.csv")
    else:
        output = Path(output)
        is_dir = (
            as_dir
            or output.is_dir()
            or str(output).endswith(("/", "\\"))
            or (output.suffix == "" and not output.exists())
        )
        if is_dir:
            output.mkdir(parents=True, exist_ok=True)
            result = output / input_path.name
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            result = output

    if result.resolve() == input_path.resolve():
        raise ValueError(
            f"Output path {result} is the input file; choose a different --output "
            "so the questions CSV is not overwritten."
        )
    return result


def read_resume_state(
    out_path: Path, df_full: pd.DataFrame, question_col: str = "question"
) -> Tuple[Optional[pd.DataFrame], int]:
    """
    Load a partial output file for ``--continue``.

    Returns ``(existing_df, start_idx)``; ``(None, 0)`` when there is nothing to resume.
    Raises ValueError when the existing output does not belong to this input (its
    questions differ from the first rows of the input), so rows are never mixed up.
    """
    out_path = Path(out_path)
    if not out_path.exists():
        return None, 0
    existing = pd.read_csv(out_path)
    n = len(existing)
    if n == 0:
        return None, 0
    if n > len(df_full):
        raise ValueError(
            f"Existing output has {n} rows but the input only {len(df_full)}; "
            "it does not match this input."
        )
    if question_col in existing.columns and question_col in df_full.columns:
        old = [cell_text(q) for q in existing[question_col]]
        new = [cell_text(q) for q in df_full[question_col].iloc[:n]]
        if old != new:
            raise ValueError(
                f"Existing output {out_path} does not match the first {n} questions "
                "of the input; refusing to append. Remove it or choose another --output."
            )
    return existing, n


def write_csv_atomic(df: pd.DataFrame, path: Path) -> Path:
    """Write ``df`` to ``path`` via a temp file so an interrupted write never truncates it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, quoting=csv.QUOTE_ALL)
    try:
        os.replace(tmp, path)
    except OSError as exc:
        raise OSError(
            f"Could not replace {path} ({exc}); the complete results are in {tmp}"
        ) from exc
    return path


def _mean_or_none(series: pd.Series) -> Optional[float]:
    series = pd.to_numeric(series, errors="coerce")
    return float(series.mean()) if series.notna().any() else None


def summarize(df: pd.DataFrame) -> Dict[str, Any]:
    """Aggregate a results frame. Metric columns are those with a ``<col>_latency_ms``."""
    summary: Dict[str, Any] = {
        "n_rows": int(len(df)),
        "agent_success_rate": None,
        "mean_agent_latency_ms": None,
        "metric_means": {},
        "metric_confidence_means": {},
        "metric_margin_means": {},
    }
    if "agent_success" in df:
        ok = df["agent_success"].map(lambda v: str(v).strip().lower() in ("true", "1"))
        summary["agent_success_rate"] = float(ok.mean()) if len(df) else None
    if "agent_latency_ms" in df:
        summary["mean_agent_latency_ms"] = _mean_or_none(df["agent_latency_ms"])

    for col in df.columns:
        if (
            col.endswith(_METRIC_DETAIL_SUFFIXES)
            or f"{col}_latency_ms" not in df.columns
            or not pd.api.types.is_numeric_dtype(df[col])
        ):
            continue
        summary["metric_means"][col] = _mean_or_none(df[col])
        for key, suffix in (
            ("metric_confidence_means", "_confidence"),
            ("metric_margin_means", "_margin_of_error"),
        ):
            if f"{col}{suffix}" in df:
                summary[key][col] = _mean_or_none(df[f"{col}{suffix}"])
    return summary


def write_summary(df: pd.DataFrame, out_path: Path) -> Path:
    """Write the summary next to the results: ``<name>.summary.json``."""
    path = Path(out_path).with_suffix(".summary.json")
    path.write_text(
        json.dumps(summarize(df), indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    return path


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return str(value)
