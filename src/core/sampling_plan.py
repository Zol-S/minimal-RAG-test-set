"""Sample sizes per question type for the "Until reach confidence" stop rule.

Every question type gets its own sample size ``n = (z * sigma / e)^2``, where
``sigma`` is an upper bound on the metric's standard deviation (SD):

1. the highest upper limit of the 95% bootstrap CI of the SD over the domains
   studied so far (``configs/sd_priors.csv``);
2. for metric x type cells whose SD differed significantly between domains
   (``needs_pilot``), the same limit estimated from the first ``PILOT_SIZE``
   scores of the current run, computed once and then frozen;
3. the worst case for the metric's range when no estimate exists.

Two strategies share one sample per question type (every question is scored with
every metric):

- ``joint``: all controlled metrics meet the target at the same time. The metric
  with the largest sigma sets n, with a Bonferroni correction for the number of
  controlled metrics.
- ``per_metric``: each metric meets the target on its own, without correction.

Pure Python / numpy / pandas, no Streamlit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import AbstractSet, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

JOINT = "joint"
PER_METRIC = "per_metric"
STRATEGIES = (JOINT, PER_METRIC)

#: Valid scores used to estimate the SD of a ``needs_pilot`` cell.
PILOT_SIZE = 100

#: Largest possible SD of a score bounded in [0, 1].
DEFAULT_SIGMA_BOUND = 0.5
#: Metrics with another range: cosine based scores lie in [-1, 1], so SD <= 1.
SIGMA_BOUNDS: Dict[str, float] = {"response_relevancy": 1.0}

SOURCE_PRIOR = "other domains"
SOURCE_PILOT_PENDING = "other domains, until the pilot is done"
SOURCE_PILOT = "pilot"
SOURCE_WORST_CASE = "worst case"

_PRIOR_COLUMNS = ("metric", "type", "domain", "n", "sd", "sd_upper", "needs_pilot")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def z_value(confidence: float, m: int = 1) -> float:
    """Two-sided normal quantile, Bonferroni corrected for ``m`` intervals."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1 (exclusive)")
    if m < 1:
        raise ValueError("m must be at least 1")
    return NormalDist().inv_cdf(1 - (1 - confidence) / (2 * m))


def required_n(sigma: float, confidence: float, target_moe: float, m: int = 1) -> int:
    """Smallest n with ``z * sigma / sqrt(n) <= target_moe``."""
    if sigma <= 0 or target_moe <= 0:
        raise ValueError("sigma and target_moe must be positive")
    return math.ceil((z_value(confidence, m) * sigma / target_moe) ** 2)


def sigma_bound(metric: str) -> float:
    """Worst-case SD of ``metric`` given its range."""
    return SIGMA_BOUNDS.get(metric, DEFAULT_SIGMA_BOUND)


def bootstrap_sd_upper(
    values: Sequence[float], level: float = 0.95, n_boot: int = 10_000, seed: int = 42
) -> float:
    """Upper limit of the percentile bootstrap CI of the SD; NaN below 2 values."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    sds = []
    for start in range(0, n_boot, 500):  # batches keep memory flat for large samples
        size = (min(500, n_boot - start), len(v))
        sds.append(v[rng.integers(0, len(v), size=size)].std(axis=1, ddof=1))
    return float(np.quantile(np.concatenate(sds), 0.5 + level / 2))


def _valid_score(value: Any) -> Optional[float]:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(score) else score


# ---------------------------------------------------------------------------
# SD estimates from earlier domains
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SdPrior:
    sd_upper: float  # highest upper limit over the domains
    needs_pilot: bool


def load_sd_priors(path: str | Path) -> Dict[Tuple[str, str], SdPrior]:
    """``(question type, metric) -> SdPrior`` from ``sd_priors.csv``."""
    df = pd.read_csv(path)
    missing = [c for c in _PRIOR_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {', '.join(missing)}")
    upper = pd.to_numeric(df["sd_upper"], errors="coerce")
    if df.empty or not (upper > 0).all():
        raise ValueError(f"{path}: sd_upper must be a positive number in every row")
    df = df.assign(
        sd_upper=upper,
        needs_pilot=df["needs_pilot"].astype(str).str.strip().str.lower().isin(["true", "1"]),
    )
    return {
        key: SdPrior(float(g["sd_upper"].max()), bool(g["needs_pilot"].any()))
        for key, g in df.groupby(["type", "metric"])
    }


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
@dataclass
class TypePlan:
    """Sample size of one question type and the SD bounds behind it."""

    type: str
    sigma: Dict[str, float]  # controlled metric -> SD upper bound
    source: Dict[str, str]
    pilot_pending: List[str]
    needed: Dict[str, int]  # controlled metric -> valid scores needed
    m: int  # Bonferroni factor (1 for the per-metric strategy)

    @property
    def n(self) -> int:
        return max(self.needed.values())

    @property
    def governing_metric(self) -> str:
        """Controlled metric with the largest SD bound."""
        return max(self.sigma, key=lambda k: self.sigma[k])


def controlled_metrics(
    selected: Sequence[str], priors: Mapping[Tuple[str, str], SdPrior]
) -> List[str]:
    """Selected metrics that decide when a type is finished.

    Metrics without an SD estimate are only reported: at the worst-case SD they
    would set every sample size. When none of the selected metrics has an
    estimate, all of them are controlled at the worst case.
    """
    known = {metric for _, metric in priors}
    with_prior = [m for m in selected if m in known]
    return with_prior or list(selected)


def _needed(
    sigma: Mapping[str, float],
    pilot_pending: Sequence[str],
    strategy: str,
    confidence: float,
    target_moe: float,
) -> Dict[str, int]:
    if strategy == JOINT:
        n = required_n(max(sigma.values()), confidence, target_moe, len(sigma))
        needed = {k: n for k in sigma}
    else:
        needed = {k: required_n(s, confidence, target_moe) for k, s in sigma.items()}
    for k in pilot_pending:
        needed[k] = max(needed[k], PILOT_SIZE)
    return needed


def build_plan(
    types: Sequence[str],
    selected: Sequence[str],
    priors: Mapping[Tuple[str, str], SdPrior],
    confidence: float,
    target_moe: float,
    strategy: str = JOINT,
    not_applicable: AbstractSet[Tuple[str, str]] = frozenset(),
) -> List[TypePlan]:
    """One ``TypePlan`` per question type.

    ``not_applicable`` lists ``(type, metric)`` cells that never get a score.
    Types without any controlled metric left are not part of the plan.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}. Known: {', '.join(STRATEGIES)}")
    controlled = controlled_metrics(selected, priors)
    plan = []
    for t in types:
        metrics = [k for k in controlled if (t, k) not in not_applicable]
        if not metrics:
            continue
        sigma: Dict[str, float] = {}
        source: Dict[str, str] = {}
        pending: List[str] = []
        for k in metrics:
            prior = priors.get((t, k))
            if prior is None:
                sigma[k], source[k] = sigma_bound(k), SOURCE_WORST_CASE
            else:
                sigma[k] = min(prior.sd_upper, sigma_bound(k))
                source[k] = SOURCE_PILOT_PENDING if prior.needs_pilot else SOURCE_PRIOR
                if prior.needs_pilot:
                    pending.append(k)
        plan.append(
            TypePlan(
                type=t,
                sigma=sigma,
                source=source,
                pilot_pending=pending,
                needed=_needed(sigma, pending, strategy, confidence, target_moe),
                m=len(metrics) if strategy == JOINT else 1,
            )
        )
    return plan


# ---------------------------------------------------------------------------
# Progress of a run
# ---------------------------------------------------------------------------
class PlanTracker:
    """Picks the next question type and decides when each type is finished.

    A type is finished when every controlled metric has enough *valid* scores.
    It is given up when it used ``attempt_factor`` times its planned questions,
    so types whose scores keep failing cannot run forever.
    """

    def __init__(
        self,
        plan: Sequence[TypePlan],
        confidence: float,
        target_moe: float,
        strategy: str = JOINT,
        attempt_factor: float = 1.5,
    ) -> None:
        if attempt_factor < 1:
            raise ValueError("attempt_factor must be at least 1")
        self.plan: Dict[str, TypePlan] = {p.type: p for p in plan}
        self.confidence = confidence
        self.target_moe = target_moe
        self.strategy = strategy
        self.attempt_factor = attempt_factor
        self.attempts: Dict[str, int] = {t: 0 for t in self.plan}
        self.scores: Dict[str, Dict[str, List[float]]] = {
            t: {k: [] for k in p.sigma} for t, p in self.plan.items()
        }
        self._order = list(self.plan)
        self._pos = 0

    # -- state ------------------------------------------------------------
    def max_attempts(self, t: str) -> int:
        return math.ceil(self.plan[t].n * self.attempt_factor)

    def reached(self, t: str) -> bool:
        p = self.plan[t]
        return not p.pilot_pending and all(
            len(self.scores[t][k]) >= n for k, n in p.needed.items()
        )

    def finished(self, t: str) -> bool:
        return self.reached(t) or self.attempts[t] >= self.max_attempts(t)

    def missing(self, t: str) -> int:
        """Valid scores still needed by the metric that is furthest behind."""
        p = self.plan[t]
        return max(0, max(n - len(self.scores[t][k]) for k, n in p.needed.items()))

    @property
    def planned(self) -> int:
        return sum(p.n for p in self.plan.values())

    @property
    def remaining(self) -> int:
        """Questions still expected, assuming every metric gets a score."""
        return sum(
            min(self.missing(t), self.max_attempts(t) - self.attempts[t])
            for t in self.plan
            if not self.finished(t)
        )

    @property
    def all_reached(self) -> bool:
        return all(self.reached(t) for t in self.plan)

    # -- run loop ---------------------------------------------------------
    def next_type(self) -> Optional[str]:
        """Next unfinished type (round robin), counted as one attempt."""
        for _ in self._order:
            t = self._order[self._pos % len(self._order)]
            self._pos += 1
            if not self.finished(t):
                self.attempts[t] += 1
                return t
        return None

    def record(self, t: str, row: Mapping[str, Any]) -> None:
        """Add the scores of one evaluated question."""
        for k, values in self.scores[t].items():
            score = _valid_score(row.get(k))
            if score is not None:
                values.append(score)
        self._finish_pilots(t)

    def _finish_pilots(self, t: str) -> None:
        p = self.plan[t]
        done = [k for k in p.pilot_pending if len(self.scores[t][k]) >= PILOT_SIZE]
        if not done:
            return
        for k in done:
            upper = bootstrap_sd_upper(self.scores[t][k][:PILOT_SIZE])
            # A pilot without variation (up to rounding) says nothing about the SD.
            varies = upper > 1e-9
            p.sigma[k] = min(upper, sigma_bound(k)) if varies else sigma_bound(k)
            p.source[k] = SOURCE_PILOT if varies else SOURCE_WORST_CASE
            p.pilot_pending.remove(k)
        p.needed = _needed(
            p.sigma, p.pilot_pending, self.strategy, self.confidence, self.target_moe
        )

    # -- reporting --------------------------------------------------------
    def _moe(self, t: str, k: str) -> float:
        n = len(self.scores[t][k])
        if n == 0:
            return float("nan")
        p = self.plan[t]
        return z_value(self.confidence, p.m) * p.sigma[k] / math.sqrt(n)

    def _status(self, t: str) -> str:
        if self.reached(t):
            return "Target met"
        if self.finished(t):
            return "Stopped at limit"
        if self.plan[t].pilot_pending:
            return "Pilot"
        return "Running" if self.attempts[t] else "Waiting"

    def type_status(self) -> pd.DataFrame:
        """One row per type: progress, current worst MoE and status."""
        rows = []
        for t, p in self.plan.items():
            moes = [self._moe(t, k) for k in p.sigma]
            rows.append(
                {
                    "type": t,
                    "status": self._status(t),
                    "progress": 1.0 if self.reached(t) else min(1 - self.missing(t) / p.n, 0.99),
                    "valid": min(len(v) for v in self.scores[t].values()),
                    "needed": p.n,
                    "attempts": self.attempts[t],
                    "max_attempts": self.max_attempts(t),
                    "moe": float("nan") if any(math.isnan(v) for v in moes) else max(moes),
                    "governing_metric": p.governing_metric,
                }
            )
        return pd.DataFrame(rows)

    def metric_status(self) -> pd.DataFrame:
        """One row per type x controlled metric.

        ``observed_upper`` is the SD bound re-estimated from the whole run and
        ``holds`` tells whether the target is also met with that bound.
        """
        rows = []
        for t, p in self.plan.items():
            for k, s in p.sigma.items():
                values = self.scores[t][k]
                upper = bootstrap_sd_upper(values, n_boot=2_000)
                z = z_value(self.confidence, p.m)
                rows.append(
                    {
                        "type": t,
                        "metric": k,
                        "mean": float(np.mean(values)) if values else float("nan"),
                        "moe": self._moe(t, k),
                        "n": len(values),
                        "needed": p.needed[k],
                        "sigma": s,
                        "source": p.source[k],
                        "observed_upper": upper,
                        "holds": len(values) > 1 and z * upper / math.sqrt(len(values)) <= self.target_moe,
                        "met": k not in p.pilot_pending and len(values) >= p.needed[k],
                    }
                )
        return pd.DataFrame(rows)
