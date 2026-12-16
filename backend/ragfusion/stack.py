"""Wire corpus, index, BM25 and engine together."""

from __future__ import annotations

import time
from dataclasses import dataclass

from .bm25 import BM25
from .config import Settings
from .data import Doc
from .index import DenseIndex, load_or_build
from .strategies import Engine


@dataclass
class Stack:
    docs: dict[str, Doc]
    index: DenseIndex
    bm25: BM25
    engine: Engine
    rebuilt: bool


def build_stack(docs, embedder, expander, settings: Settings | None = None, *, index_dir=None,
                reranker=None, clock=time.perf_counter) -> Stack:
    settings = settings or Settings()
    index, rebuilt = load_or_build(docs, embedder, settings, index_dir)
    bm25 = BM25({i: d.full_text for i, d in docs.items()})
    engine = Engine(index, embedder, expander, bm25=bm25, reranker=reranker, docs=docs,
                    settings=settings, clock=clock)
    return Stack(docs, index, bm25, engine, rebuilt)
