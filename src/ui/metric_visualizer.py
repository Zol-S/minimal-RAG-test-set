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


# ---------------------------------------------------------------------------
# Metric catalog for the sidebar checkboxes
# default_on is only a fallback when evaluation.yaml has no metrics block;
# the UI initialises checkboxes from EvaluationConfig.metrics when available.
# ---------------------------------------------------------------------------
METRIC_CATALOG = [
    # (key, label, heavy_hint or None, default_on)
    ("context_precision", "Context Precision", "heavy · many LLM calls", False),
    ("context_recall", "Context Recall", "LLM", True),
    ("context_entities_recall", "Context Entities Recall", "LLM", True),
    ("context_relevance", "Context Relevance", "LLM", True),
    ("faithfulness", "Faithfulness", "heavy · LLM", True),
    ("response_groundedness", "Response Groundedness", "LLM", True),
    ("answer_accuracy", "Answer Accuracy", "LLM", True),
    ("factual_correctness", "Factual Correctness", "LLM", True),
    ("noise_sensitivity", "Noise Sensitivity", "very heavy · multi-step LLM", False),
    ("response_relevancy", "Response Relevancy", "heavy · embeddings + LLM", True),
    ("nonllm_string_similarity", "String Similarity", None, True),
    ("metric_bleu", "BLEU", None, True),
    ("metric_chrf", "CHRF", None, True),
    ("metric_rouge_l", "ROUGE-L", None, True),
    ("corpus_mrr", "MRR", None, True),
    ("corpus_map", "MAP", None, True),
    ("corpus_ndcg@1", "nDCG@1", None, True),
    ("corpus_ndcg@3", "nDCG@3", None, True),
    ("corpus_ndcg@5", "nDCG@5", None, True),
    ("corpus_ndcg@10", "nDCG@10", None, True),
    ("corpus_map@1", "MAP@1", None, True),
    ("corpus_map@3", "MAP@3", None, True),
    ("corpus_map@5", "MAP@5", None, True),
    ("corpus_map@10", "MAP@10", None, True),
]
