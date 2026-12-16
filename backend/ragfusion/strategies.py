"""Retrieval arms over one shared index.

A  single-query dense            B  variants only, RRF
C  original + variants, RRF      D  original + variants, max-score union
E  BM25                          F  single query + cross-encoder rerank (optional)
Ablations use the arm@n form, e.g. "C@2" or "C@6".
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from .config import Settings
from .fusion import max_score_union, rrf, rrf_breakdown
from .vectors import l2_normalize

STAGES = ("expand", "embed", "search", "fuse")
ARM_RE = re.compile(r"^([A-F])(?:@(\d+))?$")


class StrategyUnavailable(RuntimeError):
    pass


def parse_arm(arm: str) -> tuple[str, int | None]:
    m = ARM_RE.match(arm)
    if not m:
        raise ValueError(f"unknown arm: {arm!r}")
    return m.group(1), (int(m.group(2)) if m.group(2) is not None else None)


@dataclass
class StrategyResult:
    arm: str
    strategy: str
    query: str
    ranking: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    lists: list[list[str]] = field(default_factory=list)          # lists that were fused
    list_labels: list[str] = field(default_factory=list)
    variants: list[str] = field(default_factory=list)
    cosines: list[float] = field(default_factory=list)            # variant vs original
    text_rankings: list[list[str]] = field(default_factory=list)  # [original, *variants], all searched
    contributions: dict[str, list[dict]] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    llm_calls: int = 0
    fallback: bool = False

    @property
    def latency_ms(self) -> float:
        return round(sum(self.timings_ms.values()), 6)


def drift_report(original_ranking: list[str], variants: list[str], variant_rankings: list[list[str]],
                 cosines: list[float], gold, k: int = 5) -> list[dict]:
    """Which gold docs each variant uniquely found (vs the original) or lost."""
    gold = set(gold)
    base = set(original_ranking[:k])
    out = []
    for text, ranking, cos in zip(variants, variant_rankings, cosines):
        top = set(ranking[:k])
        out.append({"text": text, "cosine": round(float(cos), 6),
                    "unique_found": sorted((top - base) & gold), "lost": sorted((base - top) & gold)})
    return out


class Engine:
    def __init__(self, index, embedder, expander, *, bm25=None, reranker=None, docs=None,
                 settings: Settings | None = None, clock: Callable[[], float] = time.perf_counter):
        self.index, self.embedder, self.expander = index, embedder, expander
        self.bm25, self.reranker, self.docs = bm25, reranker, docs or {}
        self.settings = settings or Settings()
        self.clock = clock

    def run(self, arm: str, query: str, *, n_variants: int | None = None, top_k: int = 20,
            rrf_k: int | None = None) -> StrategyResult:
        strategy, n_arm = parse_arm(arm)
        n = n_arm if n_arm is not None else (self.settings.n_variants if n_variants is None else n_variants)
        k = self.settings.rrf_k if rrf_k is None else rrf_k
        depth = self.settings.retrieval_depth
        timings = {s: 0.0 for s in STAGES}
        res = StrategyResult(arm=arm, strategy=strategy, query=query)

        def timed(stage: str, fn):
            t0 = self.clock()
            out = fn()
            timings[stage] += round((self.clock() - t0) * 1000.0, 6)
            return out

        if strategy == "E":
            if self.bm25 is None:
                raise StrategyUnavailable("BM25 index not built")
            hits = timed("search", lambda: self.bm25.search(query, depth))
            res.lists, res.list_labels = [[d for d, _ in hits]], ["bm25"]
            res.scores = dict(hits)
            res.ranking = [d for d, _ in hits][:top_k]
        elif strategy in ("A", "F"):
            vec = timed("embed", lambda: l2_normalize(self.embedder.encode([query], is_query=True)))
            hits = timed("search", lambda: self.index.search_vec(vec[0], depth))
            res.lists, res.list_labels = [[d for d, _ in hits]], ["original"]
            res.scores = dict(hits)
            res.ranking = [d for d, _ in hits][:top_k]
            if strategy == "F":
                if self.reranker is None:
                    raise StrategyUnavailable("cross-encoder model is not available locally")
                cands = [(d, self.docs[d].full_text if d in self.docs else d) for d, _ in hits]
                ranked = timed("fuse", lambda: self.reranker.rerank(query, cands))
                res.ranking = [d for d, _ in ranked][:top_k]
                res.scores = dict(ranked)
            res.text_rankings = [[d for d, _ in hits]]
        else:  # B, C, D
            variants: list[str] = []
            if n > 0:
                exp = timed("expand", lambda: self.expander.expand(query, n))
                variants, res.fallback = exp.variants, exp.fallback
                res.llm_calls = 1
            texts = [query] + variants
            vecs = timed("embed", lambda: l2_normalize(self.embedder.encode(texts, is_query=True)))
            per_text = [timed("search", lambda v=v: self.index.search_vec(v, depth)) for v in vecs]
            res.variants = variants
            res.cosines = [round(float(vecs[0] @ v), 6) for v in vecs[1:]]
            res.text_rankings = [[d for d, _ in h] for h in per_text]
            use = list(range(len(texts))) if strategy in ("C", "D") else (list(range(1, len(texts))) or [0])
            labels = ["original"] + [f"variant {i}" for i in range(1, len(texts))]
            res.list_labels = [labels[i] for i in use]
            res.lists = [res.text_rankings[i] for i in use]
            if strategy == "D":
                fused = timed("fuse", lambda: max_score_union([per_text[i] for i in use]))
            else:
                fused = timed("fuse", lambda: rrf(res.lists, k))
                res.contributions = rrf_breakdown(res.lists, k)
            res.scores = dict(fused)
            res.ranking = [d for d, _ in fused][:top_k]
        res.timings_ms = timings
        return res


class CrossEncoderReranker:
    def __init__(self, model):
        self._model = model

    def rerank(self, query: str, candidates: list[tuple[str, str]]) -> list[tuple[str, float]]:
        scores = self._model.predict([(query, text) for _, text in candidates])
        pairs = [(doc_id, float(s)) for (doc_id, _), s in zip(candidates, scores)]
        return sorted(pairs, key=lambda p: (-p[1], p[0]))


def load_reranker_if_available(name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    """Returns a reranker only if the model is already cached locally (never downloads)."""
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoderReranker(CrossEncoder(name, local_files_only=True))
    except Exception:
        return None
