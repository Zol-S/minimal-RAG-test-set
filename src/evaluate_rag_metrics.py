#!/usr/bin/env python3
"""
Unified RAG Evaluation CLI (agent-driven)

Loads a questions CSV, invokes the agent defined in configs/agent.yaml for
every row, scores only the metrics marked true in configs/evaluation.yaml,
and writes an enriched results CSV + summary JSON.

Usage (from project root):
  python src/evaluate_rag_metrics.py -i sample_questions.csv
  python src/evaluate_rag_metrics.py -i questions.csv -o results_dir --limit 5
  python src/evaluate_rag_metrics.py -i questions.csv -o results_dir --continue --limit 10
  python src/evaluate_rag_metrics.py -i questions.csv --no-agent
  python src/evaluate_rag_metrics.py -i questions.csv \\
      --agent-config configs/agent.yaml \\
      --eval-config configs/evaluation.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Path bootstrap: project root contains configs/ and src/
# ---------------------------------------------------------------------------
SRC_ROOT = Path(__file__).resolve().parent          # .../src
PROJECT_ROOT = SRC_ROOT.parent                      # .../ (configs sibling)
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from core.agent_runner import AgentRunner
from core.config import AgentConfig, EvaluationConfig
from core.evaluator import OnTheFlyEvaluator
from core.results_io import (
    read_resume_state,
    resolve_output_path,
    summarize,
    write_csv_atomic,
    write_summary,
)


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "On-the-fly RAG metrics evaluation: call agent, then score "
            "enabled metrics with latency, tokens, confidence & margin of error."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "-i",
        "--input",
        required=True,
        type=Path,
        help="Input questions CSV (must contain a 'question' column)",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path. If a directory is given, the result is written inside "
            "it using the same filename as the input. If a file path is given, "
            "it is used as-is. Defaults to <input_stem>_evaluated.csv next to the input."
        ),
    )
    p.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help=(
            "Maximum number of rows to process. Without --continue this is the "
            "first N rows of the input; with --continue it is the number of "
            "*new* rows to evaluate from the resume point."
        ),
    )
    p.add_argument(
        "--continue",
        dest="continue_eval",
        action="store_true",
        help=(
            "If the resolved output file already exists and has fewer rows than "
            "the input CSV, resume evaluation from the next missing row and append."
        ),
    )
    p.add_argument(
        "--agent-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "agent.yaml",
        help="Path to agent.yaml",
    )
    p.add_argument(
        "--eval-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "evaluation.yaml",
        help="Path to evaluation.yaml",
    )
    p.add_argument(
        "--no-agent",
        action="store_true",
        help=(
            "Do not call the agent; expect generation_answer "
            "(and optionally generation_chunks) already present in the CSV"
        ),
    )
    p.add_argument(
        "--question-col",
        default="question",
        help="Column name holding the question text",
    )
    p.add_argument(
        "--answer-col",
        default="answer",
        help="Column name holding the gold / reference answer",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if not args.input.exists():
        print(f"[error] Input file not found: {args.input}", file=sys.stderr)
        return 1

    print(f"[info] Loading questions from {args.input} ...")
    df_full = pd.read_csv(args.input)
    print(f"[info] Loaded {len(df_full)} rows, columns: {list(df_full.columns)}")

    if args.question_col not in df_full.columns:
        print(f"[error] Missing required column '{args.question_col}'", file=sys.stderr)
        return 1

    for label, path in (("Agent", args.agent_config), ("Eval", args.eval_config)):
        if not path.exists():
            print(f"[error] {label} config not found: {path}", file=sys.stderr)
            return 1

    try:
        out_path = resolve_output_path(args.input, args.output)
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    print(f"[info] Output path: {out_path}")

    # Continue / resume logic
    existing_df: Optional[pd.DataFrame] = None
    start_idx = 0
    if args.continue_eval:
        try:
            existing_df, start_idx = read_resume_state(
                out_path, df_full, args.question_col
            )
        except (ValueError, pd.errors.ParserError, OSError) as exc:
            print(f"[error] Cannot resume: {exc}", file=sys.stderr)
            return 1
        if existing_df is None:
            print("[info] --continue set but no existing output found; starting fresh.")
        elif start_idx >= len(df_full):
            print(
                f"[info] Output already complete ({start_idx} rows). Nothing to do."
            )
            return 0
        else:
            print(
                f"[info] Continuing from row {start_idx} "
                f"({len(df_full) - start_idx} remaining)"
            )

    df = df_full.iloc[start_idx:]
    if args.limit is not None:
        df = df.head(args.limit)
        print(f"[info] Limited to {len(df)} row(s) (from input index {start_idx})")

    if len(df) == 0:
        print("[info] No rows to process.")
        return 0

    try:
        agent_cfg = AgentConfig.from_yaml(args.agent_config)
        eval_cfg = EvaluationConfig.from_yaml(args.eval_config, base_dir=PROJECT_ROOT)
    except (OSError, ValueError, TypeError) as exc:
        print(f"[error] Invalid configuration: {exc}", file=sys.stderr)
        return 1

    print(
        f"[info] Enabled metrics: "
        f"{', '.join(eval_cfg.enabled_metric_names()) or '(none)'}"
    )
    if eval_cfg.use_llm:
        print(
            f"[info] LLM judge: entry={eval_cfg.llm_entry!r} "
            f"provider={eval_cfg.llm_provider!r} model={eval_cfg.llm_model!r} "
            f"api_key={'set' if eval_cfg.llm_api_key else 'not set'} "
            f"base_url={eval_cfg.llm_base_url!r}"
        )
        if not eval_cfg.llm_api_key:
            print(
                "[warn] No API key resolved from llm config; LLM metrics need "
                "OPENAI_API_KEY in the environment.",
                flush=True,
            )

    call_agent = not args.no_agent
    if call_agent:
        print("[info] Calling agent on-the-fly for every question ...")
    else:
        print("[info] Using pre-existing generation_answer columns (no agent call)")

    with tqdm(total=len(df), desc="Evaluating", unit="q") as pbar:

        def on_progress(done: int, total: int, row_ev, elapsed: float) -> None:
            pbar.n = done
            q = row_ev.question
            pbar.set_postfix(
                last=q[:40] + ("…" if len(q) > 40 else ""),
                elapsed=f"{elapsed:.1f}s",
                refresh=True,
            )

        evaluator = OnTheFlyEvaluator(
            agent=AgentRunner(agent_cfg),
            eval_config=eval_cfg,
            progress_callback=on_progress,
        )
        try:
            new_df = evaluator.evaluate_dataframe(
                df,
                question_col=args.question_col,
                answer_col=args.answer_col,
                call_agent=call_agent,
            )
        except RuntimeError as exc:  # e.g. missing API key
            print(f"[error] {exc}", file=sys.stderr)
            return 1

    result_df = (
        pd.concat([existing_df, new_df], ignore_index=True)
        if existing_df is not None
        else new_df
    )
    write_csv_atomic(result_df, out_path)
    print(f"[info] Wrote enriched CSV -> {out_path}")
    if evaluator.interrupted:
        print(
            f"[warn] Interrupted: {len(new_df)} of {len(df)} new rows saved. "
            "Re-run with --continue to resume.",
            file=sys.stderr,
        )
        return 130

    print(f"[info] Wrote summary -> {write_summary(result_df, out_path)}")

    summary = summarize(result_df)
    print("\n[summary] Metric means (± margin of error):")
    for name, val in summary["metric_means"].items():
        if val is None:
            continue
        moe = summary["metric_margin_means"].get(name)
        conf = summary["metric_confidence_means"].get(name)
        moe_s = f" ± {moe:.3f}" if moe is not None else ""
        conf_s = f"  (conf {conf:.2f})" if conf is not None else ""
        print(f"  {name:32s}: {val:.4f}{moe_s}{conf_s}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
