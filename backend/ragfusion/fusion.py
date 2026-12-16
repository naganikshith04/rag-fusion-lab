"""Reciprocal rank fusion and the naive max-score union."""

from __future__ import annotations

from typing import Sequence


def _dedupe(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def rrf_breakdown(lists: Sequence[Sequence[str]], k: int = 60) -> dict[str, list[dict]]:
    """Per-doc list of {list, rank, term} where term = 1/(k+rank), rank from 1."""
    if k <= 0:
        raise ValueError("k must be positive")
    out: dict[str, list[dict]] = {}
    for li, lst in enumerate(lists):
        for rank, doc in enumerate(_dedupe(lst), start=1):
            out.setdefault(doc, []).append({"list": li, "rank": rank, "term": 1.0 / (k + rank)})
    return out


def rrf(lists: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    breakdown = rrf_breakdown(lists, k)
    scores = {doc: sum(t["term"] for t in terms) for doc, terms in breakdown.items()}
    return sorted(scores.items(), key=lambda kv: (-round(kv[1], 12), kv[0]))


def max_score_union(lists_with_scores: Sequence[Sequence[tuple[str, float]]]) -> list[tuple[str, float]]:
    """Naive fusion: each doc keeps the best raw score it got in any list."""
    best: dict[str, float] = {}
    for lst in lists_with_scores:
        seen: set[str] = set()
        for doc, score in lst:
            if doc in seen:
                continue
            seen.add(doc)
            if doc not in best or score > best[doc]:
                best[doc] = float(score)
    return sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))
