"""Document-level metrics and paired bootstrap.

Multi-gold convention: recall@k is the *fraction* of gold documents found in the
top k (not any-hit). MRR@10 uses the first gold hit. Chunk hits are collapsed to
documents before any metric is computed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def _dedupe(ranked: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for d in ranked:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def recall_at_k(ranked: Sequence[str], gold: Sequence[str] | set[str], k: int) -> float:
    gold = set(gold)
    if not gold:
        return 0.0
    return len(set(_dedupe(ranked)[:k]) & gold) / len(gold)


def gold_rank(ranked: Sequence[str], gold: Sequence[str] | set[str]) -> int | None:
    gold = set(gold)
    for i, d in enumerate(_dedupe(ranked), start=1):
        if d in gold:
            return i
    return None


def mrr_at_k(ranked: Sequence[str], gold: Sequence[str] | set[str], k: int = 10) -> float:
    r = gold_rank(ranked, gold)
    return 1.0 / r if r is not None and r <= k else 0.0


@dataclass(frozen=True)
class Interval:
    mean: float
    lo: float
    hi: float

    @property
    def contains_zero(self) -> bool:
        return self.lo <= 0.0 <= self.hi

    def as_dict(self) -> dict:
        return {"mean": round(self.mean, 6), "lo": round(self.lo, 6), "hi": round(self.hi, 6)}


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 1337, confidence: float = 0.95) -> Interval:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return Interval(0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return Interval(float(arr.mean()), float(lo), float(hi))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, seed: int = 1337) -> Interval:
    """CI of mean(b - a) over per-question differences."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    diffs = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    return bootstrap_ci(diffs, n_boot=n_boot, seed=seed)


def classify_pair(a: float, b: float, eps: float = 1e-9) -> str:
    """'win' if b beats a on this question, 'loss' if worse, else 'tie'."""
    if b > a + eps:
        return "win"
    if b < a - eps:
        return "loss"
    return "tie"
