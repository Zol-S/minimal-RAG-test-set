
import pandas as pd
import pytest

import generate_qa_set as gq
from export_pdf_to_csv import detect_chapter


def _chunks(n=40):
    return pd.DataFrame(
        {
            "source": ["b.pdf"] * n,
            "chunks": [f"chunk {i}" for i in range(n)],
            "chapter": [f"Chapter {i % 4}" for i in range(n)],
        }
    )


def test_sampling_types_and_randomness():
    out = gq.perform_content_sampling(_chunks(), num_entries=5)
    assert list(out["type"].unique())[:3] == ["single-hop", "multi-hop", "negative_unsupported_questions"]
    assert (out["type"].value_counts() == 5).all()
    a = out[out["type"] == "negative_unsupported_questions"]["chunks"].tolist()
    import numpy as np
    seen = set()
    for seed in range(5):
        np.random.seed(seed)
        seen.add(tuple(gq.sample_random(_chunks(), 5)["chunks"]))
    assert len(seen) > 1 and len(a) == 5


def test_sampling_blank_and_too_few():
    df = _chunks(4)
    df.loc[0, "chunks"] = None
    with pytest.raises(ValueError):
        gq.perform_content_sampling(df, 2)  # document_maximization needs 5 chunks


def test_generation_failure_dropped(monkeypatch):
    def fake(message, model, **kw):
        if "chunk 1" in message:
            raise RuntimeError("nope")
        return {"question": "Q?", "answer": "A", "model": model, "input_token_count": 1,
                "output_token_count": 1, "elapsed_time": 0.1}
    monkeypatch.setattr(gq, "call_llm_json", fake)
    df = pd.DataFrame({"type": ["single-hop"] * 2, "source": ["s"] * 2, "chapter": ["c"] * 2,
                       "chunks": ["chunk 0", "chunk 1"]})
    out = gq.generate_questions(df, "m")
    assert len(out) == 1 and out.loc[0, "question"] == "Q?"


def test_qa_cli_skip_generation(tmp_path):
    inp = tmp_path / "c.csv"
    _chunks().to_csv(inp, index=False)
    assert gq.main(["-i", str(inp), "-o", str(tmp_path / "o"), "-n", "3", "--skip-generation", "--seed", "1"]) == 0
    assert list((tmp_path / "o").glob("qa_set_b.pdf_*.csv"))


@pytest.mark.parametrize(
    "line,expected",
    [
        ("Chapter 1: Intro", ("1", "Intro")),
        ("CHAPTER IV", ("IV", "")),
        ("IV. Methods", ("IV", "Methods")),
        ("12 Results", ("12", "Results")),
        ("I think the plan works", None),
        ("MIX of things", None),
        ("chapter did it", None),
    ],
)
def test_detect_chapter(line, expected):
    assert detect_chapter(line) == expected
