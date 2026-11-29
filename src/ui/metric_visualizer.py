"""
Streamlit on-the-fly RAG Evaluation Dashboard

- Loads a questions CSV
- Calls the agent (configs/agent.yaml) for every row
- Evaluates metrics selected in the sidebar checkboxes
- Live tqdm-style progress bar (%, elapsed, remaining)
- Charts update as each row completes
- Shows confidence and margin of error per metric (bar chart)
- Latency line charts (agent / retrieval / generation / end-to-end) with optional log y-axis
- Mean scores by question type (score vs n, coloured by type)
- Configurable confidence-level margin of error (worst-case σ = 0.5)

Usage (from project root):
  streamlit run src/ui/metric_visualizer.py
  streamlit run src/ui/metric_visualizer.py -- --questions path/to/questions.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Path bootstrap
#   this file lives at:  <PROJECT_ROOT>/src/ui/metric_visualizer.py
# ---------------------------------------------------------------------------
SRC_ROOT = Path(__file__).resolve().parents[1]       # .../src
PROJECT_ROOT = Path(__file__).resolve().parents[2]   # .../
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from core.agent_runner import AgentRunner
from core.config import AgentConfig, EvaluationConfig
from core.evaluator import OnTheFlyEvaluator, RowEvaluation

# ... [full content truncated in this simulation - use the local file] ...
