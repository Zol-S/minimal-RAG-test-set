"""Command-line arguments (passed after Streamlit's ``--`` separator)."""

from __future__ import annotations

import argparse

from ui.chunk_evaluator.paths import PROJECT_ROOT


# ---------------------------------------------------------------------------
# CLI args (Streamlit -- separator)
# ---------------------------------------------------------------------------
def parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--input-csv", type=str, default="")
    parser.add_argument(
        "--agent-config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "agent.yaml"),
    )
    parser.add_argument(
        "--eval-config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "evaluation.yaml"),
    )
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--question-col", type=str, default="question")
    parser.add_argument("--answer-col", type=str, default="answer")
    # Streamlit may pass unknown args; ignore them
    args, _ = parser.parse_known_args()
    return args
