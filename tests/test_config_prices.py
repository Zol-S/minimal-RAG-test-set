import pytest
import yaml

from core.config import AgentConfig, EvaluationConfig, load_llm_config


def _write(path, data):
    path.write_text(yaml.safe_dump(data))
    return path


def test_agent_prices_from_yaml(tmp_path):
    cfg = AgentConfig.from_yaml(_write(tmp_path / "agent.yaml", {"agent": {
        "url": "http://x", "input_token_price_per_million_tokens": 0.1,
        "output_token_price_per_million_tokens": "0.5"}}))
    assert cfg.input_token_price_per_million_tokens == 0.1
    assert cfg.output_token_price_per_million_tokens == 0.5


def test_agent_prices_default_to_zero(tmp_path):
    cfg = AgentConfig.from_yaml(_write(tmp_path / "agent.yaml", {"agent": {"url": "http://x"}}))
    assert cfg.input_token_price_per_million_tokens == 0.0
    assert cfg.output_token_price_per_million_tokens == 0.0


@pytest.mark.parametrize("bad", ["cheap", -1])
def test_agent_bad_price_raises(tmp_path, bad):
    with pytest.raises(ValueError, match="input_token_price_per_million_tokens"):
        AgentConfig.from_yaml(_write(tmp_path / "agent.yaml", {"agent": {
            "input_token_price_per_million_tokens": bad}}))


def test_llm_prices_reach_evaluation_config(tmp_path):
    llm = _write(tmp_path / "llm.yaml", {"judge": {
        "provider": "openai/gpt-6-luna", "api_key": "k",
        "input_token_price_per_million_tokens": 0.1,
        "output_token_price_per_million_tokens": 0.5}})
    assert load_llm_config(str(llm), "judge")["output_price"] == 0.5
    ev = _write(tmp_path / "evaluation.yaml", {"llm": {"config_path": str(llm), "entry": "judge"}})
    cfg = EvaluationConfig.from_yaml(ev)
    assert (cfg.llm_input_price, cfg.llm_output_price) == (0.1, 0.5)
    assert cfg.llm_api_key == "k"


def test_llm_bad_price_is_not_swallowed(tmp_path):
    llm = _write(tmp_path / "llm.yaml", {"judge": {
        "provider": "openai/x", "output_token_price_per_million_tokens": "n/a"}})
    ev = _write(tmp_path / "evaluation.yaml", {"llm": {"config_path": str(llm), "entry": "judge"}})
    with pytest.raises(ValueError, match="output_token_price_per_million_tokens"):
        EvaluationConfig.from_yaml(ev)
