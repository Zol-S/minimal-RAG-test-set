import math
from pathlib import Path

import numpy as np
import pytest

from core.question_generator import QUESTION_PROMPTS
from core.sampling_plan import (
    JOINT,
    PER_METRIC,
    PILOT_SIZE,
    SOURCE_PILOT,
    SOURCE_PILOT_PENDING,
    SOURCE_WORST_CASE,
    PlanTracker,
    SdPrior,
    bootstrap_sd_upper,
    build_plan,
    controlled_metrics,
    load_sd_priors,
    required_n,
    sigma_bound,
)

PRIORS_CSV = Path(__file__).resolve().parents[1] / "configs" / "sd_priors.csv"

# rag_sample_size_results_v0.xlsx, document_maximization (IT): Bootstrap s_upp -> n, pilot-based.
WORKBOOK = {
    "answer_accuracy": (0.2528, 273),
    "context_entities_recall": (0.3696, 584),
    "context_recall": (0.3153, 425),
    "context_relevance": (0.2155, 199),
    "factual_correctness": (0.2219, 211),
    "faithfulness": (0.4332, 801),
    "response_groundedness": (0.437137909380362, 816),
    "response_relevancy": (0.3121, 416),
}


def _priors(**sigmas):
    return {("t", k): SdPrior(*v) if isinstance(v, tuple) else SdPrior(v, False) for k, v in sigmas.items()}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def test_required_n_matches_the_statisticians_workbook():
    sizes = {k: required_n(s, 0.95, 0.03) for k, (s, _) in WORKBOOK.items()}
    assert sizes == {k: n for k, (_, n) in WORKBOOK.items()}
    assert sum(sizes.values()) == 3725
    assert required_n(WORKBOOK["response_groundedness"][0], 0.95, 0.03, m=12) == 1744


def test_worst_case_depends_on_the_metric_range():
    assert required_n(sigma_bound("faithfulness"), 0.95, 0.03) == 1068
    assert required_n(sigma_bound("response_relevancy"), 0.95, 0.03) == 4269


def test_bootstrap_sd_upper():
    v = [0.0, 0.0, 0.0, 1.0] * 25
    assert np.std(v, ddof=1) < bootstrap_sd_upper(v) < 0.51
    assert bootstrap_sd_upper(v) == bootstrap_sd_upper(v)
    assert bootstrap_sd_upper([0.3] * 20) == pytest.approx(0)
    assert math.isnan(bootstrap_sd_upper([0.3]))


# ---------------------------------------------------------------------------
# Priors file
# ---------------------------------------------------------------------------
def test_shipped_priors_cover_every_type():
    priors = load_sd_priors(PRIORS_CSV)
    assert {t for t, _ in priors} == set(QUESTION_PROMPTS)
    assert {m for _, m in priors} == set(WORKBOOK)
    assert len(priors) == 64 and sum(p.needs_pilot for p in priors.values()) == 11
    # highest domain wins: IT 0.4714, medical 0.3869, legal 0.3865
    assert priors[("linguistic_complexity", "context_recall")].sd_upper == 0.4714


def test_priors_file_is_validated(tmp_path):
    p = tmp_path / "p.csv"
    p.write_text("metric,type\na,b\n")
    with pytest.raises(ValueError, match="missing column"):
        load_sd_priors(p)
    p.write_text("metric,type,domain,n,sd,sd_upper,needs_pilot\na,b,IT,200,0.1,,false\n")
    with pytest.raises(ValueError, match="sd_upper"):
        load_sd_priors(p)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
def test_joint_plan_uses_largest_sigma_with_bonferroni():
    p = build_plan(["t"], ["a", "b"], _priors(a=0.2, b=0.4), 0.95, 0.05, JOINT)[0]
    assert p.governing_metric == "b" and p.m == 2
    assert p.needed == {"a": p.n, "b": p.n} and p.n == required_n(0.4, 0.95, 0.05, m=2)


def test_per_metric_plan_has_no_correction_and_own_sizes():
    p = build_plan(["t"], ["a", "b"], _priors(a=0.2, b=0.4), 0.95, 0.05, PER_METRIC)[0]
    assert p.needed == {"a": required_n(0.2, 0.95, 0.05), "b": required_n(0.4, 0.95, 0.05)}
    assert p.n == p.needed["b"] and p.m == 1


def test_strategies_agree_for_a_single_metric():
    sizes = [build_plan(["t"], ["a"], _priors(a=0.3), 0.95, 0.05, s)[0].n for s in (JOINT, PER_METRIC)]
    assert sizes[0] == sizes[1]


def test_metrics_without_estimate_are_report_only_unless_alone():
    priors = _priors(a=0.2)
    assert controlled_metrics(["a", "mrr"], priors) == ["a"]
    p = build_plan(["t"], ["mrr"], priors, 0.95, 0.05)[0]
    assert p.sigma == {"mrr": 0.5} and p.source["mrr"] == SOURCE_WORST_CASE


def test_not_applicable_cells_are_left_out():
    cells = {("neg", "mrr")}
    assert [p.type for p in build_plan(["t", "neg"], ["mrr"], {}, 0.95, 0.1, not_applicable=cells)] == ["t"]
    neg = build_plan(["neg"], ["mrr", "map"], {}, 0.95, 0.1, not_applicable=cells)[0]
    assert list(neg.sigma) == ["map"] and neg.m == 1


def test_pilot_cells_need_at_least_the_pilot_size():
    p = build_plan(["t"], ["a"], _priors(a=(0.3, True)), 0.95, 0.2)[0]
    assert p.pilot_pending == ["a"] and p.source["a"] == SOURCE_PILOT_PENDING
    assert p.n == PILOT_SIZE > required_n(0.3, 0.95, 0.2)


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------
def _tracker(types, priors, moe=0.2, **kw):
    metrics = sorted({m for _, m in priors})
    return PlanTracker(build_plan(types, metrics, priors, 0.95, moe), 0.95, moe, **kw)


def test_tracker_cycles_and_skips_finished_types():
    priors = {("t", "a"): SdPrior(0.1, False), ("u", "a"): SdPrior(0.3, False)}
    tr = _tracker(["t", "u"], priors)
    assert (tr.plan["t"].n, tr.plan["u"].n) == (1, 9)
    order = []
    while (t := tr.next_type()) is not None:
        order.append(t)
        tr.record(t, {"a": 0.5})
    assert order == ["t"] + ["u"] * 9
    assert tr.all_reached and tr.remaining == 0


def test_only_valid_scores_count_and_attempts_are_capped():
    tr = _tracker(["t"], _priors(a=0.3), attempt_factor=2.0)
    n = 0
    while (t := tr.next_type()) is not None:
        n += 1
        tr.record(t, {"a": None if n % 3 else float("nan")})
    assert n == 18 and not tr.all_reached and tr.remaining == 0
    row = tr.type_status().iloc[0]
    assert row["status"] == "Stopped at limit" and row["valid"] == 0 and math.isnan(row["moe"])
    assert not tr.metric_status()["met"].any()


def test_every_controlled_metric_must_have_enough_scores():
    tr = _tracker(["t"], _priors(a=0.2, b=0.2))
    need = tr.plan["t"].n
    for _ in range(need):
        tr.record("t", {"a": 0.5, "b": None})
    assert not tr.reached("t") and tr.missing("t") == need


def test_pilot_updates_n_once_and_keeps_its_rows():
    tr = _tracker(["t"], _priors(a=(0.2, True)), moe=0.05)
    for i in range(PILOT_SIZE - 1):
        tr.record("t", {"a": float(i % 2)})
    assert tr.plan["t"].source["a"] == SOURCE_PILOT_PENDING
    tr.record("t", {"a": 1.0})
    p = tr.plan["t"]
    assert p.source["a"] == SOURCE_PILOT and not p.pilot_pending
    assert 0.49 < p.sigma["a"] <= 0.5  # raised from 0.2, capped at the worst case
    frozen = p.sigma["a"], p.n
    assert p.n == required_n(p.sigma["a"], 0.95, 0.05)
    for _ in range(50):
        tr.record("t", {"a": 0.5})
    assert (p.sigma["a"], p.n) == frozen
    assert len(tr.scores["t"]["a"]) == PILOT_SIZE + 50


def test_pilot_without_variation_falls_back_to_worst_case():
    tr = _tracker(["t"], _priors(a=(0.2, True)), moe=0.05)
    for _ in range(PILOT_SIZE):
        tr.record("t", {"a": 0.3})
    assert tr.plan["t"].sigma["a"] == 0.5 and tr.plan["t"].source["a"] == SOURCE_WORST_CASE


def test_metric_status_reports_target_and_observed_sd():
    tr = _tracker(["t"], _priors(a=0.1), moe=0.05)
    for i in range(tr.plan["t"].n):
        tr.record("t", {"a": float(i % 2)})
    row = tr.metric_status().iloc[0]
    assert row["met"] and row["moe"] <= 0.05
    assert row["observed_upper"] > row["sigma"] and not row["holds"]


def test_higher_sd_is_harmless_when_another_metric_set_the_sample_size():
    tr = _tracker(["t"], _priors(a=0.05, b=0.5), moe=0.1)
    for i in range(tr.plan["t"].n):
        tr.record("t", {"a": 0.2 * (i % 2), "b": 0.5})
    row = tr.metric_status().set_index("metric").loc["a"]
    assert row["observed_upper"] > row["sigma"] and row["holds"]
