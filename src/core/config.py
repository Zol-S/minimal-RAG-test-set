"""YAML configuration loaders for agent and evaluation settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

LEXICAL_METRIC_NAMES = ("metric_bleu", "metric_chrf", "metric_rouge_l")

# Defaults used when evaluation.yaml has no metrics block (UI overrides these).
DEFAULT_METRICS: Dict[str, bool] = {
    "context_precision": False,
    "context_recall": True,
    "context_entities_recall": True,
    "context_relevance": True,
    "faithfulness": True,
    "response_groundedness": True,
    "answer_accuracy": True,
    "factual_correctness": True,
    "noise_sensitivity": False,
    "response_relevancy": True,
    "nonllm_string_similarity": True,
    "ragas_bleu": False,
    "ragas_chrf": False,
    "ragas_rouge": False,
    "metric_bleu": True,
    "metric_chrf": True,
    "metric_rouge_l": True,
    "corpus_mrr": True,
    "corpus_map": True,
    "corpus_ndcg@1": True,
    "corpus_ndcg@3": True,
    "corpus_ndcg@5": True,
    "corpus_ndcg@10": True,
    "corpus_map@1": True,
    "corpus_map@3": True,
    "corpus_map@5": True,
    "corpus_map@10": True,
}


def load_yaml(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


INPUT_PRICE_KEY = "input_token_price_per_million_tokens"
OUTPUT_PRICE_KEY = "output_token_price_per_million_tokens"


def _price(data: Dict[str, Any], key: str, source: str) -> float:
    """Token price in USD per 1M tokens; 0.0 when the key is missing or empty."""
    raw = data.get(key)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return 0.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' in {source} must be a number, got {raw!r}") from None
    if value < 0:
        raise ValueError(f"'{key}' in {source} must not be negative, got {value}")
    return value


def load_llm_config(
    config_path: Optional[str],
    entry: str,
) -> Dict[str, Any]:
    """
    Load one named entry from llm.yaml.

    Returns a dict with provider, model, api_key, base_url and the token prices
    (``input_price`` / ``output_price``, USD per 1M tokens). ``provider`` is the
    LiteLLM-style model string (e.g. ``anthropic/claude-haiku-5-5``); ``model`` is the
    bare model name for OpenAI-compatible clients. Nothing is written to the process
    environment; callers pass ``api_key`` / ``base_url`` to the client explicitly.
    """
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"LLM config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh) or {}
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} must contain a mapping of named entries.")

    if entry not in config:
        raise KeyError(
            f"Entry '{entry}' not found in {config_path}. "
            f"Available keys: {list(config.keys())}"
        )

    entry_cfg = config[entry] or {}
    provider = str(entry_cfg.get("provider") or entry_cfg.get("model") or "")
    if not provider:
        raise ValueError(f"No 'provider' or 'model' key under '{entry}' in config.")

    api_key = entry_cfg.get("api_key") or entry_cfg.get("api-key") or ""
    base_url = (
        entry_cfg.get("base_url") or entry_cfg.get("base-url") or entry_cfg.get("api_base")
    )
    model = entry_cfg.get("model")

    # Derive model from provider string when missing, e.g. "anthropic/claude-haiku-5-5"
    if not model:
        model = provider.split("/", 1)[1] if "/" in provider else provider

    return {
        "provider": provider,
        "model": model,
        "api_key": api_key,
        "base_url": base_url,
        "input_price": _price(entry_cfg, INPUT_PRICE_KEY, f"{config_path} [{entry}]"),
        "output_price": _price(entry_cfg, OUTPUT_PRICE_KEY, f"{config_path} [{entry}]"),
    }


@dataclass
class AgentConfig:
    """How to invoke the RAG agent over HTTP."""

    url: Optional[str] = "http://localhost:8000/agent"
    method: str = "POST"
    question_field: str = "question"
    request_body: Dict[str, Any] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)
    timeout_s: float = 120.0
    answer_key: str = "answer"
    contexts_key: str = "chunks"
    contexts_key_fallback: str = "contexts"
    plain_text_fallback: bool = True
    # USD per 1M tokens, used for the cost panels (0 = unknown)
    input_token_price_per_million_tokens: float = 0.0
    output_token_price_per_million_tokens: float = 0.0

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AgentConfig":
        data = load_yaml(path)
        # Support nested under "agent:" or flat
        if "agent" in data and isinstance(data["agent"], dict):
            data = data["agent"]
        headers = data.get("headers") or {}
        # Drop commented-style nulls / non-string values
        headers = {str(k): str(v) for k, v in headers.items() if v is not None}
        return cls(
            url=data.get("url", cls.url),
            method=str(data.get("method", "POST")).upper(),
            question_field=data.get("question_field", "question"),
            request_body=dict(data.get("request_body") or {}),
            headers=headers,
            timeout_s=float(data.get("timeout_s", 120.0)),
            answer_key=data.get("answer_key", "answer"),
            contexts_key=data.get("contexts_key", "chunks"),
            plain_text_fallback=bool(data.get("plain_text_fallback", True)),
            input_token_price_per_million_tokens=_price(data, INPUT_PRICE_KEY, str(path)),
            output_token_price_per_million_tokens=_price(data, OUTPUT_PRICE_KEY, str(path)),
        )


def _resolve_config_path(raw: str, *roots: Path) -> str:
    """Resolve a relative config path against the first root where it exists."""
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    for root in roots:
        candidate = root / p
        if candidate.exists():
            return str(candidate)
    return str(roots[0] / p)


@dataclass
class EvaluationConfig:
    """Which metrics to run and how."""

    # metric_name -> enabled
    metrics: Dict[str, bool] = field(default_factory=dict)
    # Ranking
    relevance_threshold: float = 0.25
    k_values: List[int] = field(default_factory=lambda: [1, 3, 5, 10])
    # LLM judge
    llm_config_path: Optional[str] = None
    llm_entry: str = "claude_5_5"
    embedding_model: str = "text-embedding-3-small"
    # Resolved from llm.yaml (filled by from_yaml)
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_model: Optional[str] = None
    llm_provider: Optional[str] = None
    # Judge / question-generator token prices from llm.yaml (USD per 1M tokens)
    llm_input_price: float = 0.0
    llm_output_price: float = 0.0
    use_llm: bool = True
    use_ranking: bool = True
    use_lexical: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path, base_dir: str | Path | None = None) -> "EvaluationConfig":
        path = Path(path)
        data = load_yaml(path)
        metrics = data.get("metrics") or {}
        # Normalise to bool; fall back to package defaults when the YAML
        # has no metrics block (selection is done in the Streamlit UI).
        if metrics:
            metrics = {k: bool(v) for k, v in metrics.items()}
        else:
            metrics = dict(DEFAULT_METRICS)
        ranking = data.get("ranking") or {}
        llm = data.get("llm") or {}
        llm_path = llm.get("config_path")
        # Relative LLM config paths resolve against base_dir (project root) first,
        # then against the directory of the evaluation yaml.
        if llm_path:
            root = Path(base_dir) if base_dir else path.parent.parent
            llm_path = _resolve_config_path(llm_path, root, path.parent)
        llm_entry = llm.get("entry", "claude_5_5")
        embedding_model = llm.get("embedding_model", "text-embedding-3-small")

        # Eagerly resolve credentials from llm.yaml so the evaluator never
        # constructs AsyncOpenAI without an api_key.
        llm_api_key = None
        llm_base_url = None
        llm_model = None
        llm_provider = None
        llm_input_price = 0.0
        llm_output_price = 0.0
        if llm_path:
            try:
                resolved = load_llm_config(llm_path, llm_entry)
                llm_api_key = resolved.get("api_key") or None
                llm_base_url = resolved.get("base_url") or None
                llm_model = resolved.get("model") or None
                llm_provider = resolved.get("provider") or None
                llm_input_price = float(resolved.get("input_price") or 0.0)
                llm_output_price = float(resolved.get("output_price") or 0.0)
            except Exception as exc:
                # A malformed price is a config error, not a missing credential.
                if INPUT_PRICE_KEY in str(exc) or OUTPUT_PRICE_KEY in str(exc):
                    raise
                # Keep going; the runner raises a clear error if no key is available
                print(f"[warn] Could not load LLM config '{llm_path}' entry '{llm_entry}': {exc}")

        return cls(
            metrics=metrics,
            relevance_threshold=float(
                ranking.get("relevance_threshold", 0.25)
            ),
            k_values=list(ranking.get("k_values") or [1, 3, 5, 10]),
            llm_config_path=llm_path,
            llm_entry=llm_entry,
            embedding_model=embedding_model,
            llm_api_key=llm_api_key,
            llm_base_url=llm_base_url,
            llm_model=llm_model,
            llm_provider=llm_provider,
            llm_input_price=llm_input_price,
            llm_output_price=llm_output_price,
            use_llm=bool(data.get("use_llm", True)),
            use_ranking=bool(data.get("use_ranking", True)),
            use_lexical=bool(data.get("use_lexical", True)),
        )

    def apply_metric_selection(self, selected: Dict[str, bool]) -> None:
        """Override enabled metrics from the UI checkboxes.

        Also tweaks master switches so we do not spin up LLM / ranking
        machinery when nothing in that family is selected.
        """
        self.metrics = {k: bool(v) for k, v in selected.items()}
        self.use_lexical = any(self.metrics.get(k) for k in LEXICAL_METRIC_NAMES)
        self.use_ranking = any(
            v for k, v in self.metrics.items() if k.startswith("corpus_")
        )
        self.use_llm = any(
            v
            for k, v in self.metrics.items()
            if k not in LEXICAL_METRIC_NAMES and not k.startswith("corpus_")
        )

    def is_enabled(self, name: str) -> bool:
        """Return True if the metric should be computed."""
        if name in LEXICAL_METRIC_NAMES:
            return self.use_lexical and self.metrics.get(name, True)
        if name.startswith("corpus_"):
            return self.use_ranking and self.metrics.get(name, True)
        return self.metrics.get(name, False)

    def enabled_metric_names(self) -> List[str]:
        return [k for k, v in self.metrics.items() if v]
