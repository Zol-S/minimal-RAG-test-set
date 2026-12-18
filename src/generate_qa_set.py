#!/usr/bin/env python3
"""
CLI Question Generator for RAG Failure Modes

Samples chunks from a pre-chunked CSV for several failure-mode types and, unless
--skip-generation is given, asks an LLM (via LiteLLM) for one question/answer pair
per sample.

Usage (from the project root):
  python src/generate_qa_set.py --input chunks.csv --output-dir ./output
  python src/generate_qa_set.py -i chunks.csv -o ./output --skip-generation --seed 1
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from tqdm import tqdm

# Make `core` importable when run as `python src/generate_qa_set.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.config import load_llm_config  # noqa: E402
from core.Helper import Log  # noqa: E402
from core.question_generator import QuestionGenerator  # noqa: E402


# ===========================================================================
# Sampling helpers
# ===========================================================================

def sample_random(df: pd.DataFrame, num_entries: int) -> pd.DataFrame:
    """Uniform random sample of up to ``num_entries`` rows."""
    if num_entries < 1:
        raise ValueError("num_entries must be a positive integer")
    return df.sample(n=min(num_entries, len(df))).reset_index(drop=True)


def sample_stratified(
    df: pd.DataFrame,
    num_entries: int,
    stratification_base: Union[str, Sequence[str]],
) -> pd.DataFrame:
    """
    Stratified sample of ``num_entries`` rows, proportional to the strata sizes.

    ``stratification_base`` is a column name or a list of column names. When
    ``num_entries`` >= len(df) the whole frame is returned.
    """
    if isinstance(stratification_base, str):
        by: Union[str, List[str]] = stratification_base
        columns = [stratification_base]
    elif isinstance(stratification_base, (list, tuple)):
        columns = list(stratification_base)
        by = columns if len(columns) > 1 else columns[0]
    else:
        raise TypeError(
            "stratification_base must be a column name (str) or a list of column names"
        )

    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError(f"Column(s) not found in DataFrame: {missing}")
    if num_entries < 1:
        raise ValueError("num_entries must be a positive integer")
    if num_entries >= len(df):
        return df.copy()

    counts = df.groupby(by).size()
    exact = counts / len(df) * num_entries
    sizes = np.floor(exact).astype(int)
    remainder = num_entries - int(sizes.sum())
    if remainder > 0:
        sizes.loc[(exact - sizes).nlargest(remainder).index] += 1

    samples = [
        group.sample(n=min(int(sizes.loc[key]), len(group)))
        for key, group in df.groupby(by)
        if sizes.loc[key] > 0
    ]
    if not samples:
        return df.iloc[0:0].copy()
    return pd.concat(samples).sample(frac=1).reset_index(drop=True)


def _group_row(sampled: pd.DataFrame, column: str) -> Dict[str, List[str]]:
    return {
        "source": sampled["source"].astype(str).tolist(),
        "chunks": sampled[column].astype(str).tolist(),
        "chapter": sampled["chapter"].astype(str).tolist(),
    }


def sample_multiple(
    df: pd.DataFrame,
    num_chunks: int,
    num_entries: int,
    column: str = "chunks",
) -> pd.DataFrame:
    """
    Draw ``num_entries`` groups of ``num_chunks`` distinct rows. Each output row holds
    the ``source``, ``chunks`` and ``chapter`` values of its group as lists.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame")
    if num_chunks < 1 or num_entries < 1:
        raise ValueError("num_chunks and num_entries must be positive integers")
    if num_chunks > len(df):
        raise ValueError(
            f"num_chunks ({num_chunks}) cannot exceed the number of rows ({len(df)})"
        )
    return pd.DataFrame(
        [_group_row(df.sample(n=num_chunks), column) for _ in range(num_entries)]
    )


def sample_cross_section(
    df: pd.DataFrame,
    num_chunks: int,
    num_entries: int,
    column: str = "chunks",
) -> pd.DataFrame:
    """
    Like :func:`sample_multiple`, but each group takes one chunk from each of
    ``num_chunks`` different chapters when enough chapters exist.
    """
    chapters = df["chapter"].unique().tolist()
    if len(chapters) < num_chunks:
        return sample_multiple(df, num_chunks, num_entries, column)

    rows = []
    for _ in range(num_entries):
        chosen = np.random.choice(chapters, size=num_chunks, replace=False)
        sampled = pd.concat(
            [df[df["chapter"] == ch].sample(n=1) for ch in chosen], ignore_index=True
        )
        rows.append(_group_row(sampled, column))
    return pd.DataFrame(rows)


# ===========================================================================
# Content sampling
# ===========================================================================

def perform_content_sampling(
    chunks_df: pd.DataFrame,
    num_entries: int = 10,
) -> pd.DataFrame:
    """Run the sampling strategy of every failure-mode type and merge the results."""
    df = chunks_df.copy()
    df["chunks"] = df["chunks"].fillna("").astype(str)
    df = df[df["chunks"].str.strip() != ""]
    df["chapter"] = df["chapter"].fillna("unknown")
    df["source"] = df["source"].fillna("unknown")
    if df.empty:
        raise ValueError("Input has no non-empty chunks to sample from.")

    # type -> sampler. Order is the output order.
    # linguistic_complexity is sampled at random: the Flesch-ranking its prompt
    # describes is not implemented.
    samplers = {
        "single-hop": lambda: sample_stratified(df, num_entries, "chapter"),
        "multi-hop": lambda: sample_multiple(df, 2, num_entries),
        "negative_unsupported_questions": lambda: sample_random(df, num_entries),
        "linguistic_complexity": lambda: sample_random(df, num_entries),
        "document_maximization": lambda: sample_multiple(df, 5, num_entries),
        "cross_section_synthesis": lambda: sample_cross_section(df, 3, num_entries),
        "ambiguous": lambda: sample_stratified(df, num_entries, "chapter"),
        "terminological_variation": lambda: sample_stratified(df, num_entries, "chapter"),
    }
    frames = []
    for qtype, sampler in samplers.items():
        frame = sampler()[["source", "chapter", "chunks"]].copy()
        frame.insert(0, "type", qtype)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


# ===========================================================================
# CLI
# ===========================================================================

def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a RAG failure-mode question set from pre-chunked text. "
            "Samples chunks for single-hop, multi-hop, negative-unsupported, "
            "linguistic-complexity, document-maximization, cross-section-synthesis, "
            "ambiguous and terminological-variation questions and optionally calls "
            "an LLM to produce the question/answer pairs."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to the input CSV (must contain columns 'source', 'chunks' and 'chapter').",
    )
    parser.add_argument(
        "--output-dir", "-o", required=True,
        help="Directory where the resulting QA CSV will be written.",
    )
    parser.add_argument(
        "--num-entries", "-n", type=_positive_int, default=10,
        help="Number of samples to draw for each failure-mode type.",
    )
    parser.add_argument(
        "--llm-config", default=None,
        help="Path to llm.yaml (optional). If omitted, uses the LLM_MODEL env var.",
    )
    parser.add_argument(
        "--llm-entry", default="claude_5_5",
        help="Key inside the YAML config that selects the model / API key.",
    )
    parser.add_argument(
        "--model", default=None,
        help="Override the model name (litellm format). Takes precedence over config.",
    )
    parser.add_argument(
        "--max-tokens", type=_positive_int, default=1024,
        help="Maximum tokens for each LLM completion.",
    )
    parser.add_argument(
        "--skip-generation", action="store_true",
        help="Only perform sampling + merge; do not call the LLM.",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility of sampling.",
    )
    return parser.parse_args(argv)


def _resolve_llm(args: argparse.Namespace) -> Dict[str, Optional[str]]:
    """Model name plus optional credentials from --model / --llm-config / LLM_MODEL."""
    import os

    cfg: Dict[str, Any] = {}
    if args.llm_config:
        cfg = load_llm_config(args.llm_config, args.llm_entry)
    model = args.model or cfg.get("provider") or os.environ.get("LLM_MODEL")
    if not model:
        raise ValueError(
            "No model: pass --model or --llm-config, or set the LLM_MODEL environment variable."
        )
    return {
        "model": model,
        "api_key": cfg.get("api_key") or None,
        "api_base": cfg.get("base_url") or None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.seed is not None:
        np.random.seed(args.seed)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
        return 1

    print(f"Loading CSV: {input_path}")
    chunks_df = pd.read_csv(input_path)
    missing = {"source", "chunks", "chapter"} - set(chunks_df.columns)
    if missing:
        print(
            f"ERROR: Input CSV is missing required column(s): {sorted(missing)}",
            file=sys.stderr,
        )
        return 1
    print(f"  -> {len(chunks_df)} rows, columns: {list(chunks_df.columns)}")

    print(f"\nPerforming content sampling (n={args.num_entries} per type)...")
    try:
        pdf_all = perform_content_sampling(chunks_df, num_entries=args.num_entries)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("  Type distribution:")
    print(pdf_all["type"].value_counts().to_string())

    if args.skip_generation:
        print("\n--skip-generation set -> skipping LLM calls.")
    else:
        try:
            llm = _resolve_llm(args)
        except (OSError, KeyError, ValueError) as exc:
            print(f"ERROR resolving LLM model: {exc}", file=sys.stderr)
            return 1
        print(f"\nGenerating questions with model: {llm['model']}")
        generator = QuestionGenerator(
            model=llm["model"],
            max_tokens=args.max_tokens,
            api_key=llm["api_key"],
            api_base=llm["api_base"],
        )
        pdf_all = generator.generate(pdf_all)
        if pdf_all.empty:
            print("ERROR: no question could be generated.", file=sys.stderr)
            return 1

    # Output filename from the first source, restricted to safe characters
    source = pdf_all.loc[0, "source"]
    if isinstance(source, list):
        source = source[0] if source else "unknown"
    safe_source = re.sub(r"[^\w.\- ]", "_", Path(str(source)).name) or "unknown"
    out_file = Path(args.output_dir) / f"qa_set_{safe_source}.csv"

    cols = [
        "type", "source", "chapter", "question", "chunks", "answer",
        "model", "input_token_count", "output_token_count", "elapsed_time",
    ]
    cols = [c for c in cols if c in pdf_all.columns]
    with Log.save_file(out_file) as filename:
        pdf_all[cols].to_csv(filename, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
