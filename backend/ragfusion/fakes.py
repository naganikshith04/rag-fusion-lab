"""Deterministic fakes so tests and the offline demo need no torch, downloads or Ollama."""

from __future__ import annotations

import re
import zlib
from typing import Sequence

import numpy as np

from .expand import ExpansionResult, ExpansionUnavailable

_STOP = set(
    "the a an of in on to and or is are was were by for with as at it its that this how what why who which "
    "do does did use from into when than many while be can".split()
)


class FakeEmbedder:
    """Hashed bag-of-words vectors. Deterministic, no downloads."""

    name = "fake-hash-embedder"

    def __init__(self, dim: int = 2048):
        self.dim = dim

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in re.findall(r"\w+", text.lower()):
                if tok not in _STOP:
                    out[i, zlib.crc32(tok.encode("utf-8")) % self.dim] += 1.0
        return out


class ScriptedExpander:
    """Expander with scripted variants (or simple templates) and call counters."""

    model = "fake-llm"
    digest = "fake-digest"

    def __init__(self, script: dict[str, list[str]] | None = None, available: bool = True):
        self.script = script or {}
        self.available = available
        self.calls = self.requests = self.fallbacks = 0

    def ping(self) -> bool:
        return self.available

    def expand(self, query: str, n: int) -> ExpansionResult:
        if n <= 0:
            return ExpansionResult()
        self.requests += 1
        if not self.available:
            raise ExpansionUnavailable("scripted expander is offline")
        self.calls += 1
        variants = self.script.get(query) or [
            f"information about {query}", f"{query} explained",
            f"studies on {query}", f"what is known regarding {query}",
            f"overview of {query}", f"evidence concerning {query}",
        ]
        return ExpansionResult(list(variants[:n]), llm_calls=1)
