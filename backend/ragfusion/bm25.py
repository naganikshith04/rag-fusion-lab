"""Small Okapi BM25 used as a sanity-floor arm."""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids = sorted(docs)
        self.lengths: dict[str, int] = {}
        self.postings: dict[str, list[tuple[str, int]]] = {}
        for doc_id in self.ids:
            tokens = tokenize(docs[doc_id])
            self.lengths[doc_id] = len(tokens)
            for term, tf in Counter(tokens).items():
                self.postings.setdefault(term, []).append((doc_id, tf))
        self.n = len(self.ids)
        self.avgdl = (sum(self.lengths.values()) / self.n) if self.n else 0.0

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        scores: dict[str, float] = {}
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for doc_id, tf in self.postings.get(term, ()):
                norm = 1.0 - self.b + self.b * self.lengths[doc_id] / (self.avgdl or 1.0)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]
