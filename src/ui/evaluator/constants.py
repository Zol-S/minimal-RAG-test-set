"""Constants for the on-the-fly chunk evaluator."""

from __future__ import annotations

from core.question_generator import QUESTION_PROMPTS
from core.sampling_plan import JOINT, PER_METRIC

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
REQUIRED_COLUMNS = ("source", "chunks", "chapter")
FAILURE_MODES = list(QUESTION_PROMPTS.keys())

METRIC_CATALOG = [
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
    ("mrr", "MRR", None, True),
    ("map", "MAP", None, True),
    ("ndcg@1", "nDCG@1", None, True),
    ("ndcg@3", "nDCG@3", None, True),
    ("ndcg@5", "nDCG@5", None, True),
]

PER_QUESTION_RANKING = {"mrr", "map", "ndcg@1", "ndcg@3", "ndcg@5", "ndcg@10"}

# "Until reach confidence": what the target applies to, and how a sample is sized
SCOPE_PER_TYPE = "Each question type"
SCOPE_POOLED = "All question types pooled"
STRATEGY_LABELS = {JOINT: "All metrics together", PER_METRIC: "Each metric on its own"}
# Runs with a target per question type redraw the live charts after every question
# up to the first number, then only once per interval
CHARTS_EVERY_QUESTION = 100
CHART_INTERVAL = 10

STAGES = ["Generating question", "Querying agent", "Evaluating answer"]
# Font Awesome Free (solid) icon names
ICONS = ["circle-question", "robot", "scale-balanced"]
DONE_ICON = "circle-check"
STAGE_CSS = """
<style>
.pipe{display:flex;align-items:center;gap:10px;margin:12px 0;flex-wrap:wrap}
.node{flex:1 1 160px;padding:12px;border-radius:14px;text-align:center;font-size:0.95rem;
  border:1.5px dashed var(--otf-border);color:var(--otf-muted)}
.node.done{border:1.5px solid var(--otf-accent);color:var(--otf-accent);background:var(--otf-accent-soft)}
.node.active{border:1.5px solid var(--otf-amber);color:var(--otf-heading);background:var(--otf-amber-soft);
  font-weight:600;animation:otf-pulse 1.4s ease-in-out infinite}
.arrow{color:var(--otf-border)}
@keyframes otf-pulse{0%,100%{box-shadow:0 0 0 0 rgba(217,119,6,.55)}50%{box-shadow:0 0 0 9px rgba(217,119,6,0)}}
@media (prefers-reduced-motion: reduce){.node.active{animation:none}}
</style>
"""
