import json
import math

import pandas as pd
import pytest

from core.agent_runner import AgentRunner
from core.config import AgentConfig, EvaluationConfig, load_llm_config
from core.data_prep import cell_text, chunk_score, extract_contexts, parse_generation_chunks
from core.evaluator import OnTheFlyEvaluator
from core.results_io import (
    read_resume_state,
    resolve_output_path,
    summarize,
    write_csv_atomic,
)


def test_cell_text_nan():
    assert cell_text(float("nan")) == ""
    assert cell_text(None) == ""
    assert cell_text(3) == "3"


def test_parse_chunks_json_with_apostrophe():
    raw = json.dumps([{"text": "it's fine", "score": 1}])
    assert parse_generation_chunks(raw)[0]["text"] == "it's fine"
    assert parse_generation_chunks("[{'text': 'x'}]") == [{"text": "x"}]
    assert parse_generation_chunks("garbage") == []
    assert parse_generation_chunks(float("nan")) == []


def test_chunk_score_none_and_order():
    assert chunk_score({"score": None}) == 0.0
    assert extract_contexts([{"text": "b", "score": None}, {"text": "a", "score": 2}]) == ["a", "b"]


def test_llm_config_no_env_mutation(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    p = tmp_path / "llm.yaml"
    p.write_text("e:\n  provider: anthropic/claude-x\n  api_key: sk-1\n")
    cfg = load_llm_config(str(p), "e")
    import os
    assert cfg["api_key"] == "sk-1" and cfg["model"] == "claude-x"
    assert "ANTHROPIC_API_KEY" not in os.environ
    with pytest.raises(KeyError):
        load_llm_config(str(p), "missing")


def _agent(url):
    return AgentRunner(AgentConfig(url=url, timeout_s=5))


def test_agent_ok_and_error(stub_agent):
    url, _ = stub_agent
    r = _agent(url).invoke("q1")
    assert r.success and r.answer == "answer to q1"
    assert r.contexts == ["paris is the capital of france", "unrelated text"]
    assert r.latency_ms == 500.0
    assert "answer" not in r.extra and r.extra["llm_calls"] == 2
    bad = _agent(url).invoke("boom")
    assert not bad.success and "HTTP 500" in bad.error
    assert not _agent("ftp://x").invoke("q").success


def _eval_cfg(**metrics):
    cfg = EvaluationConfig()
    cfg.apply_metric_selection(metrics)
    return cfg


def test_evaluator_no_duplicate_agent_calls_and_failure(stub_agent):
    url, calls = stub_agent
    df = pd.DataFrame(
        {
            "question": ["q1", "boom", None],
            "answer": ["answer to q1", "x", "y"],
            "chunks": ["paris is the capital of france"] * 3,
            "type": ["a", "a", "b"],
        }
    )
    ev = OnTheFlyEvaluator(_agent(url), _eval_cfg(metric_rouge_l=True, corpus_mrr=True))
    out = ev.evaluate_dataframe(df)
    assert calls.count("q1") == 1 and calls.count("boom") == 1
    assert list(out["answer"]) == ["answer to q1", "x", "y"]  # gold answer kept
    assert out.loc[0, "metric_rouge_l"] == pytest.approx(1.0)
    assert math.isnan(out.loc[1, "metric_rouge_l"])  # failed agent -> not scored
    assert not out.loc[1, "agent_success"]
    assert out.loc[0, "corpus_mrr"] == pytest.approx(1.0)  # gold ctx from input column


def test_evaluator_no_agent_nan_cells():
    df = pd.DataFrame(
        {
            "question": ["q"],
            "answer": [float("nan")],
            "generation_answer": ["hello world"],
            "generation_chunks": [json.dumps([{"chunk_id": 1, "text": "hello"}])],
        }
    )
    ev = OnTheFlyEvaluator(None, _eval_cfg(metric_rouge_l=True))
    out = ev.evaluate_dataframe(df, call_agent=False)
    assert out.loc[0, "n_contexts"] == 1


def test_results_io(tmp_path):
    inp = tmp_path / "in.csv"
    pd.DataFrame({"question": ["a", "b", "c"]}).to_csv(inp, index=False)
    assert resolve_output_path(inp) == tmp_path / "in_evaluated.csv"
    with pytest.raises(ValueError):
        resolve_output_path(inp, tmp_path)  # directory containing the input
    with pytest.raises(ValueError):
        resolve_output_path(inp, inp)
    out = tmp_path / "o.csv"
    df_full = pd.read_csv(inp)
    write_csv_atomic(pd.DataFrame({"question": ["a"], "m": [1.0], "m_latency_ms": [2.0]}), out)
    assert not (tmp_path / "o.csv.tmp").exists()
    existing, n = read_resume_state(out, df_full)
    assert n == 1
    write_csv_atomic(pd.DataFrame({"question": ["zzz"]}), out)
    with pytest.raises(ValueError):
        read_resume_state(out, df_full)
    s = summarize(pd.DataFrame({"agent_success": [True, False], "m": [1.0, 0.0], "m_latency_ms": [1, 1]}))
    assert s["agent_success_rate"] == 0.5 and s["metric_means"] == {"m": 0.5}
