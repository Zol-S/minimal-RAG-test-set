"""Screens 2 and 3 of the on-the-fly evaluator, driven with a fake agent and judge."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core.agent_runner import AgentResponse, AgentRunner
from core.evaluator import OnTheFlyEvaluator, RowEvaluation
from core.metrics import MetricResult
from core.question_generator import QuestionGenerator
from core.sampling_plan import PILOT_SIZE
from ui.evaluator.constants import FAILURE_MODES, METRIC_CATALOG, SCOPE_POOLED

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "src" / "ui" / "on_the_fly_evaluator.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    chunks = pd.DataFrame(
        {
            "source": ["s"] * 12,
            "chunks": [f"chunk text number {i}" for i in range(12)],
            "chapter": [f"c{i % 4}" for i in range(12)],
        }
    )
    csv = tmp_path / "chunks.csv"
    chunks.to_csv(csv, index=False)
    rng = np.random.default_rng(0)

    def generate(self, df, *a, **k):
        row = df.iloc[0]
        return pd.DataFrame([{"question": "q", "answer": "a", "chunks": row["chunks"], "type": row["type"]}])

    async def evaluate(self, question, reference, extra=None, gold_context=None, **k):
        enabled = [m for m, on in self.cfg.metrics.items() if on]
        return RowEvaluation(
            question=question,
            reference=reference,
            generation_answer="a",
            contexts=["chunk text number 1"],
            agent_success=True,
            extra=dict(extra or {}),
            gold_context=gold_context,
            chunks=[{"text": "chunk text number 1", "score": 1.0, "chunk_id": "1"}],
            metrics={m: MetricResult(value=float(rng.integers(0, 2))) for m in enabled},
        )

    monkeypatch.setattr(QuestionGenerator, "generate", generate)
    monkeypatch.setattr(
        AgentRunner,
        "invoke",
        lambda self, q: AgentResponse(answer="a", contexts=["chunk text number 1"], success=True, latency_ms=1.0),
    )
    monkeypatch.setattr(OnTheFlyEvaluator, "evaluate_row_async", evaluate)

    at = AppTest.from_file(APP, default_timeout=300)
    at.session_state["screen"] = 2
    at.session_state["chunks_df"] = chunks
    at.session_state["chunks_path"] = str(csv)
    at.session_state["agent_cfg_path"] = str(ROOT / "configs" / "agent.yaml")
    at.session_state["eval_cfg_path"] = str(ROOT / "configs" / "evaluation.yaml")
    at.session_state["out_dir"] = str(tmp_path / "out")
    at.run()
    assert not at.exception
    return at


def _select_metrics(at, *keys):
    for key, *_ in METRIC_CATALOG:
        at.checkbox(key=f"metric_{key}").set_value(key in keys)


def _metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def _button(at, text):
    return next(b for b in at.button if text in b.label)


def _results(at):
    return at.session_state["live_results"]


def test_plan_preview_on_screen_2(app):
    app.radio(key="stop_mode").set_value("Until reach confidence").run()
    assert not app.exception
    # 8 types, 8 metrics with a σ estimate, ±0.10 at 95%, all metrics together
    assert _metric(app, "Questions needed") == "1,329"
    captions = " ".join(c.value for c in app.caption)
    assert "without influence on the sample size" in captions and "MRR" in captions
    assert not any("omain" in s.label for s in app.selectbox)

    app.radio(key="sampling_strategy").set_value("per_metric").run()
    assert int(_metric(app, "Questions needed").replace(",", "")) < 1329

    app.multiselect(key="question_types_setup").set_value([]).run()
    assert _button(app, "Run evaluation").disabled


def test_per_type_run_stops_each_type_at_its_own_target(app):
    _select_metrics(app, "context_relevance", "mrr")
    app.multiselect(key="question_types_setup").set_value(["single-hop", "multi-hop"])
    app.radio(key="stop_mode").set_value("Until reach confidence").run()
    planned = int(_metric(app, "Questions needed"))
    _button(app, "Run evaluation").click().run()
    assert not app.exception
    counts = _results(app)["type"].value_counts()
    assert set(counts.index) == {"single-hop", "multi-hop"}
    assert counts.sum() == planned and counts["single-hop"] != counts["multi-hop"]
    assert any("reached in every question type" in s.value for s in app.success)
    # coin-flip scores vary more than in the earlier domains
    assert any("σ in this run is higher" in w.value for w in app.warning)
    assert not any("Could not render" in e.value for e in app.error)


def test_pilot_changes_the_sample_size_during_the_run(app):
    _select_metrics(app, "factual_correctness")
    app.multiselect(key="question_types_setup").set_value(["document_maximization"])
    app.radio(key="stop_mode").set_value("Until reach confidence").run()
    app.number_input(key="target_moe_per_type").set_value(0.08).run()
    assert int(_metric(app, "Questions needed")) == PILOT_SIZE
    _button(app, "Run evaluation").click().run()
    assert not app.exception
    assert len(_results(app)) == 151  # σ = 0.5 after the pilot


def test_fixed_number_and_pooled_runs_are_unchanged(app):
    _select_metrics(app, "answer_accuracy")
    app.run()
    next(n for n in app.number_input if n.label == "Number of test cases").set_value(10).run()
    _button(app, "Run evaluation").click().run()
    assert not app.exception
    assert list(_results(app)["type"]) == (FAILURE_MODES * 2)[:10]

    _button(app, "Back to configuration").click().run()
    _select_metrics(app, "answer_accuracy")
    app.radio(key="stop_mode").set_value("Until reach confidence").run()
    app.radio(key="stop_scope").set_value(SCOPE_POOLED).run()
    app.number_input(key="target_moe_pooled").set_value(0.2).run()
    _button(app, "Run evaluation").click().run()
    assert not app.exception
    assert len(_results(app)) == 25  # (1.96 * 0.5 / 0.2)^2
