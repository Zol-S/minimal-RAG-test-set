import math

import numpy as np
import pandas as pd
import pytest

from core.metrics import HAS_RANX
from ui.evaluator.helpers import (
    all_metrics_meet_moe,
    chunk_relevance_flags,
    first_relevant_rank,
    score_per_question_ranking,
)
from ui.evaluator.live_panels import NEGATIVE_MODE
from ui.evaluator.post_run import (
    bootstrap_ci,
    compute_funnel,
    compute_hit_at_k,
    compute_latency_percentiles,
    compute_metric_correlation,
    compute_miss_rate_by,
    compute_pass_by_mode,
    compute_rank_distribution,
    compute_score_by_mode_n,
    wilson_interval,
)

GOLD = ["paris is the capital of france", "bicycles need regular tyre maintenance"]
RELEVANT = {"chunk_id": "a", "score": 0.9, "text": "paris is the capital of france"}
OTHER = {"chunk_id": "b", "score": 0.5, "text": "bananas grow in tropical climates"}


# ---------------------------------------------------------------------------
# Ranking fixes
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_RANX, reason="ranx not installed")
def test_retrieval_miss_scores_zero_not_missing():
    out = score_per_question_ranking("", "", [OTHER], k_values=(1, 3), gold_chunks=GOLD)
    assert {k: v.value for k, v in out.items()} == {"mrr": 0.0, "map": 0.0, "ndcg@1": 0.0, "ndcg@3": 0.0}


@pytest.mark.skipif(not HAS_RANX, reason="ranx not installed")
def test_unretrieved_gold_chunks_lower_ndcg_and_map():
    # One of two gold chunks retrieved at rank 1: MRR is perfect, nDCG/MAP are not.
    out = score_per_question_ranking("", "", [RELEVANT, OTHER], k_values=(3,), gold_chunks=GOLD)
    assert out["mrr"].value == pytest.approx(1.0)
    assert out["map"].value == pytest.approx(0.5)
    assert out["ndcg@3"].value < 1.0
    assert out["mrr"].confidence is None and out["mrr"].margin_of_error is None


def test_nothing_retrieved_stays_missing():
    out = score_per_question_ranking("", "", [], gold_chunks=GOLD)
    assert all(v.value is None for v in out.values())


def test_first_relevant_rank_follows_scores():
    assert first_relevant_rank("", "", [RELEVANT, OTHER], gold_chunks=GOLD) == 1
    higher_other = dict(OTHER, score=0.99)
    assert first_relevant_rank("", "", [RELEVANT, higher_other], gold_chunks=GOLD) == 2
    assert first_relevant_rank("", "", [OTHER], gold_chunks=GOLD) == 0
    assert first_relevant_rank("", "", [], gold_chunks=GOLD) is None


def test_chunk_relevance_flags():
    assert chunk_relevance_flags(GOLD, "", [RELEVANT, OTHER]) == [True, False]


# ---------------------------------------------------------------------------
# MoE stop rule
# ---------------------------------------------------------------------------
def test_moe_stop_uses_each_metrics_own_n():
    # 400 rows → worst-case MoE ≈ 0.049 at 95%; metric b has only 100 values.
    rows = [{"a": 0.5, "b": (0.5 if i < 100 else None)} for i in range(400)]
    assert not all_metrics_meet_moe(rows, ["a", "b"], 0.95, 0.05)
    assert all_metrics_meet_moe(rows, ["a"], 0.95, 0.05)


def test_moe_stop_ignores_metrics_without_values_but_needs_one():
    rows = [{"a": 0.5, "c": None} for _ in range(400)]
    assert all_metrics_meet_moe(rows, ["a", "c"], 0.95, 0.05)
    assert not all_metrics_meet_moe(rows, ["c"], 0.95, 0.05)
    assert not all_metrics_meet_moe([], ["a"], 0.95, 0.05)


# ---------------------------------------------------------------------------
# Post-run compute helpers
# ---------------------------------------------------------------------------
@pytest.fixture
def df():
    return pd.DataFrame(
        {
            "type": ["single-hop"] * 4 + ["multi-hop"] * 3 + [NEGATIVE_MODE],
            "chapter": ["c1", "c1", "c2", "c2", "c1", "c2", "c2", "c1"],
            "first_relevant_rank": [1, 2, 0, 1, 0, 0, 3, np.nan],
            "answer_accuracy": [1.0, 0.8, 0.2, 0.9, 0.1, 0.3, 0.7, 0.5],
            "faithfulness": [1.0, 0.9, 0.4, 0.8, 0.2, 0.5, 0.6, np.nan],
            "agent_success": [True] * 7 + [False],
        }
    )


def test_wilson_interval():
    lo, hi = wilson_interval(8, 10, 0.95)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert all(math.isnan(v) for v in wilson_interval(0, 0))


def test_bootstrap_ci_brackets_mean():
    s = pd.Series([0.0, 1.0] * 20)
    lo, hi = bootstrap_ci(s)
    assert lo < 0.5 < hi
    assert all(math.isnan(v) for v in bootstrap_ci(pd.Series([1.0])))


def test_rank_distribution_and_hits(df):
    dist = compute_rank_distribution(df)
    assert dist.to_dict("records") == [
        {"rank": "1", "count": 2},
        {"rank": "2", "count": 1},
        {"rank": "3", "count": 1},
        {"rank": "miss", "count": 3},
    ]
    hits = compute_hit_at_k(df, (1, 3))
    assert hits[1] == pytest.approx(2 / 7) and hits[3] == pytest.approx(4 / 7)


def test_miss_rate_by_chapter(df):
    mr = compute_miss_rate_by(df, "chapter").set_index("chapter")
    assert mr.loc["c1", "n"] == 3 and mr.loc["c1", "misses"] == 1
    assert mr.loc["c2", "miss_rate"] == pytest.approx(2 / 4)


def test_funnel(df):
    f = compute_funnel(df, ["answer_accuracy"], attempted=10, n_skipped=2)
    assert f == {"Attempted": 10, "Recorded": 8, "Agent succeeded": 7, "Scored": 7}
    assert compute_funnel(df, ["answer_accuracy"], None, 2)["Attempted"] == 10


def test_score_by_mode_n(df):
    means, counts = compute_score_by_mode_n(df, ["faithfulness"], ["single-hop", "multi-hop", NEGATIVE_MODE])
    assert list(means.columns) == ["single-hop", "multi-hop", NEGATIVE_MODE]
    assert counts.loc["faithfulness", "single-hop"] == 4
    assert counts.loc["faithfulness", NEGATIVE_MODE] == 0


def test_pass_by_mode_sorted_worst_first(df):
    pr = compute_pass_by_mode(df, "answer_accuracy", 0.7, 0.95)
    assert pr["type"].iloc[0] == NEGATIVE_MODE  # 0.5 < 0.7 → 0%
    row = pr.set_index("type").loc["single-hop"]
    assert row["passed"] == 3 and row["n"] == 4 and row["low"] < 0.75 < row["high"]


def test_latency_percentiles():
    t = pd.DataFrame({"agent_s": [1.0, 2.0, 3.0, 4.0, 10.0]})
    pct = compute_latency_percentiles(t).iloc[0]
    assert pct["stage"] == "Agent response" and pct["p50"] == 3.0 and pct["max"] == 10.0


def test_metric_correlation(df):
    corr = compute_metric_correlation(df, ["answer_accuracy", "faithfulness"])
    assert corr.loc["answer_accuracy", "faithfulness"] > 0.8
    assert compute_metric_correlation(df, ["answer_accuracy"]).empty
