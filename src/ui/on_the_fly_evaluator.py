"""
Streamlit on-the-fly agent evaluator driven by a chunks CSV.

Unlike ``metric_visualizer.py`` (which scores a pre-built questions CSV), this
page:

1. Validates a chunks CSV (``source``, ``chunks``, ``chapter``) and probes the agent.
2. Lets the user pick metrics and a stop rule (fixed N or until worst-case MoE).
3. Cycles failure modes, generates a question, calls the agent, scores metrics
   (including **per-question** MRR / MAP / nDCG against the gold chunk), and
   streams live progress / latency / MoE cards.
4. Appends results to an output CSV and shows post-run analysis tabs.

Usage (from project root)::

  streamlit run src/ui/on_the_fly_evaluator.py
  streamlit run src/ui/on_the_fly_evaluator.py -- \\
      --input-csv path/to/chunks.csv \\
      --agent-config configs/agent.yaml \\
      --eval-config configs/evaluation.yaml \\
      --output-dir ./output
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit puts this file's folder (src/ui) on sys.path, not src/, so add src/
# before importing the package.
_SRC_ROOT = Path(__file__).resolve().parents[1]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

import streamlit as st  # noqa: E402

from ui.evaluator.cli import parse_cli_args  # noqa: E402
from ui.evaluator.paths import ROBOT_ICON  # noqa: E402
from ui.evaluator.screens import screen_1, screen_2, screen_3  # noqa: E402
from ui.evaluator.theme import apply_theme, render_theme_footer  # noqa: E402

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="minimal RAG tester v1.0",
    page_icon=str(ROBOT_ICON),
    layout="wide",
    initial_sidebar_state="expanded",
)

# Light theme by default; the footer toggle switches to dark.
apply_theme()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    cli = parse_cli_args()
    if "screen" not in st.session_state:
        st.session_state["screen"] = 1
    if "is_running" not in st.session_state:
        st.session_state["is_running"] = False
    if "agent_ok" not in st.session_state:
        st.session_state["agent_ok"] = False

    screen = st.session_state["screen"]
    if screen == 1:
        screen_1(cli)
    elif screen == 2:
        screen_2()
    else:
        screen_3()

    render_theme_footer()


if __name__ == "__main__":
    main()
