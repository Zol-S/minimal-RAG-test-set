import math

import numpy as np
import pandas as pd
import pytest

from ui.evaluator.live_panels import (
    NEGATIVE_MODE,
    DashboardSettings,
    compute_abstention,
    compute_attribution,
    compute_cost,
    compute_metric_failure_rates,
    compute_metric_summary,
    compute_pass_rate,
    compute_running_stats,
    compute_score_by_mode,
    compute_token_usage,
    compute_worst_questions,
    is_abstention,
    pass_metric,
    type_weighted_mean,
)


@pytest.fixture
def results():
    return pd.DataFrame(
        {
            "type": ["single-hop", "single-hop", "multi-hop", "multi-hop", NEGATIVE_MODE, NEGATIVE_MODE],
            "question": [f"q{i}" for i in range(6)],
            "answer": [f"ref{i}" for i in range(6)],
            "generation_answer": [
                "Paris",
                "Lyon",
                "It is 42",
                "The context does not mention this.",
                "I don't know based on the provided documents.",
                "The answer is 7.",
            ],
            "agent_success": [True, True, True, True, True, True],
            "answer_accuracy": [1.0, 0.0, 0.2, 0.3, np.nan, np.nan],
            "context_recall": [1.0, 1.0, 0.1, 0.9, np.nan, np.nan],
            "faithfulness": [1.0, 0.9, 0.8, 0.2, np.nan, np.nan],
            "input_tokens": [100, 100, 100, 100, 100, 100],
            "output_tokens": [10, 10, 10, 10, 10, 10],
            "answer_accuracy_input_tokens": [50] * 6,
            "answer_accuracy_output_tokens": [5] * 6,
            "generation_chunks": [[{"text": "chunk a"}], None, None, None, None, None],
        }
    )


def test_metric_summary_ci_and_needed(results):
    s = compute_metric_summary(results, ["answer_accuracy"], 0.95, target_moe=0.1).iloc[0]
    vals = results["answer_accuracy"].dropna()
    std = vals.std(ddof=1)
    assert s["n"] == 4 and s["mean"] == pytest.approx(vals.mean())
    assert s["moe"] == pytest.approx(1.95996 * std / 2)
    assert s["n_needed"] == math.ceil((1.95996 * std / 0.1) ** 2)


def test_metric_summary_baseline_delta(results):
    base = pd.DataFrame({"answer_accuracy": [0.5, 0.5]})
    s = compute_metric_summary(results, ["answer_accuracy"], 0.95, baseline=base).iloc[0]
    assert s["baseline_mean"] == 0.5


def test_score_by_mode(results):
    grid = compute_score_by_mode(results, ["answer_accuracy"], ["single-hop", "multi-hop", NEGATIVE_MODE])
    assert grid.loc["answer_accuracy", "single-hop"] == 0.5
    assert grid.loc["answer_accuracy", "multi-hop"] == pytest.approx(0.25)
    assert np.isnan(grid.loc["answer_accuracy", NEGATIVE_MODE])


def test_abstention_detection(results):
    assert is_abstention("I don't know.")
    assert is_abstention("This is not mentioned in the provided context.")
    assert not is_abstention("Paris is the capital.")
    ab = compute_abstention(results)
    assert ab["negative_rate"] == 0.5 and ab["negative_n"] == 2
    assert ab["other_rate"] == 0.25 and ab["other_n"] == 4


def test_running_stats_skips_missing():
    st = compute_running_stats(pd.Series([1.0, np.nan, 0.0, 1.0]), 0.95)
    assert list(st["row"]) == [1, 3, 4]
    assert list(st["mean"].round(4)) == [1.0, 0.5, 0.6667]
    assert np.isnan(st["low"].iloc[0])  # σ undefined for a single value
    assert (st["high"].dropna() <= 1).all()


def test_attribution_buckets(results):
    attr = compute_attribution(results, threshold=0.5)
    assert list(attr["bucket"]) == [
        "Correct",
        "Generation miss",  # good retrieval, faithful, wrong
        "Retrieval miss",
        "Hallucination",  # good retrieval but unfaithful
        "Correct",  # abstained on unsupported question
        "Hallucination",  # answered an unsupported question
    ]
    failed = results.copy()
    failed.loc[0, "agent_success"] = False
    assert compute_attribution(failed).loc[0, "bucket"] == "Agent error"


def test_metric_failure_rates(results):
    r = compute_metric_failure_rates(results, ["answer_accuracy", "mrr"]).set_index("metric")
    assert r.loc["answer_accuracy", "missing"] == 2
    assert r.loc["mrr", "rate"] == 1.0


def test_tokens_and_cost(results):
    usage = compute_token_usage(results, ["answer_accuracy"], [{"input": 20, "output": 2}] * 6)
    assert usage["agent_in"].sum() == 600 and usage["judge_in"].sum() == 300
    assert usage["gen_out"].sum() == 12
    cost = compute_cost(usage, DashboardSettings(agent_price_in=1.0, judge_price_out=10.0))
    # agent: 100 in × $1/M ; judge+gen out: 7 × $10/M
    assert cost.iloc[0] == pytest.approx((100 * 1 + 7 * 10) / 1e6)


def test_pass_rate_and_worst(results):
    assert pass_metric(results, ["faithfulness", "answer_accuracy"]) == "answer_accuracy"
    pr = compute_pass_rate(results, "answer_accuracy", 0.5, ["single-hop", "multi-hop"])
    assert pr["overall"] == 0.25 and pr["by_mode"] == {"single-hop": 0.5, "multi-hop": 0.0}
    worst = compute_worst_questions(results, "answer_accuracy", k=2)
    assert list(worst["#"]) == [2, 3]


def test_type_weighted_mean_ignores_type_sizes():
    df = pd.DataFrame({"type": ["a"] * 4 + ["b"] * 2, "m": [1.0, 1.0, 0.0, 1.0, 0.0, 0.5]})
    mean, se = type_weighted_mean(df, "m")
    assert mean == pytest.approx((0.75 + 0.25) / 2)
    assert se == pytest.approx(math.sqrt(0.25 / 4 + 0.125 / 2) / 2)
    row = compute_metric_summary(df, ["m"], 0.95, weight_by_type=True).iloc[0]
    assert row["mean"] == pytest.approx(0.5) and row["moe"] == pytest.approx(1.95996 * se)
    assert compute_metric_summary(df, ["m"], 0.95).iloc[0]["mean"] == pytest.approx(3.5 / 6)
