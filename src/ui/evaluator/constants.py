"""Constants for the on-the-fly chunk evaluator."""

from __future__ import annotations

from core.question_generator import QUESTION_PROMPTS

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
    # Per-question ranking (gold chunk = relevant)
    ("mrr", "MRR (per-question)", None, True),
    ("map", "MAP (per-question)", None, True),
    ("ndcg@1", "nDCG@1 (per-question)", None, True),
    ("ndcg@3", "nDCG@3 (per-question)", None, True),
    ("ndcg@5", "nDCG@5 (per-question)", None, True),
    ("ndcg@10", "nDCG@10 (per-question)", None, True),
    # Existing corpus-level ranking kept for compatibility
    ("corpus_mrr", "MRR (corpus)", None, False),
    ("corpus_map", "MAP (corpus)", None, False),
    ("corpus_ndcg@1", "nDCG@1 (corpus)", None, False),
    ("corpus_ndcg@3", "nDCG@3 (corpus)", None, False),
    ("corpus_ndcg@5", "nDCG@5 (corpus)", None, False),
    ("corpus_ndcg@10", "nDCG@10 (corpus)", None, False),
]

PER_QUESTION_RANKING = {"mrr", "map", "ndcg@1", "ndcg@3", "ndcg@5", "ndcg@10"}

STAGES = ["Generating question", "Querying agent", "Evaluating answer"]
ICONS = ["❓", "🤖", "⚖️"]
STAGE_CSS = """
<style>
.pipe{display:flex;align-items:center;gap:8px;margin:12px 0}
.node{flex:1;padding:10px;border-radius:10px;text-align:center;
      border:2px solid #ddd;color:#999;font-size:0.9rem}
.node.done{border-color:#2e7d32;color:#2e7d32}
.node.active{border-color:#1976d2;color:#1976d2;font-weight:600;
      animation:pulse 1.2s ease-in-out infinite}
.arrow{color:#bbb}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(25,118,210,.5)}
                 50%{box-shadow:0 0 0 8px rgba(25,118,210,0)}}
</style>
"""
