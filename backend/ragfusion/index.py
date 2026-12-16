"""Dense index: sentence-transformers embeddings in a FAISS IndexFlatIP (no pickle)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from .chunker import chunk_text, chunk_to_doc
from .config import Settings
from .data import Doc
from .vectors import l2_normalize


class Embedder(Protocol):
    name: str

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Real embedder. Imports torch lazily so tests never need it."""

    def __init__(self, model_name: str, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name)
        lower = model_name.lower()
        if "bge" in lower:
            self.query_prefix, self.doc_prefix = "Represent this sentence for searching relevant passages: ", ""
        elif "e5" in lower:
            self.query_prefix, self.doc_prefix = "query: ", "passage: "
        else:
            self.query_prefix = self.doc_prefix = ""

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> np.ndarray:
        prefix = self.query_prefix if is_query else self.doc_prefix
        vecs = self._model.encode([prefix + t for t in texts], batch_size=self.batch_size,
                                  convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def corpus_hash(docs: dict[str, Doc]) -> str:
    h = hashlib.sha256()
    for doc_id in sorted(docs):
        h.update(doc_id.encode("utf-8") + b"\x00" + docs[doc_id].full_text.encode("utf-8") + b"\x01")
    return h.hexdigest()


def make_manifest(embedder_name: str, settings: Settings, chash: str) -> dict:
    return {"embedding_model": embedder_name, "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap, "chunk_unit": settings.chunk_unit, "corpus_hash": chash}


class DenseIndex:
    def __init__(self, faiss_index, chunk_ids: list[str], manifest: dict):
        self.faiss = faiss_index
        self.chunk_ids = chunk_ids
        self.manifest = manifest

    @property
    def n_chunks(self) -> int:
        return int(self.faiss.ntotal)

    def search_vec(self, qvec, k: int) -> list[tuple[str, float]]:
        """Top-k *documents*: chunk hits collapse to the best-ranked chunk per doc."""
        n = self.n_chunks
        if n == 0 or k <= 0:
            return []
        kk = min(n, max(k * 4, k + 20))
        scores, ids = self.faiss.search(l2_normalize(qvec), kk)
        best: dict[str, float] = {}
        order: list[str] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            doc = chunk_to_doc(self.chunk_ids[int(idx)])
            if doc not in best:
                best[doc] = float(score)
                order.append(doc)
        return [(d, best[d]) for d in order[:k]]


def build_index(docs: dict[str, Doc], embedder: Embedder, settings: Settings) -> DenseIndex:
    import faiss

    chunks = []
    for doc_id in sorted(docs):
        chunks.extend(chunk_text(doc_id, docs[doc_id].full_text, settings.chunk_size,
                                 settings.chunk_overlap, settings.chunk_unit))
    if not chunks:
        raise ValueError("corpus produced no chunks")
    vecs = l2_normalize(embedder.encode([c.text for c in chunks], is_query=False))
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    manifest = make_manifest(embedder.name, settings, corpus_hash(docs))
    return DenseIndex(index, [c.chunk_id for c in chunks], manifest)


def save_index(index: DenseIndex, directory: str | Path) -> None:
    import faiss

    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index.faiss, str(d / "index.faiss"))
    (d / "chunk_ids.json").write_text(json.dumps(index.chunk_ids), encoding="utf-8")
    (d / "manifest.json").write_text(json.dumps(index.manifest, sort_keys=True), encoding="utf-8")


def load_index(directory: str | Path) -> DenseIndex | None:
    import faiss

    d = Path(directory)
    files = [d / "index.faiss", d / "chunk_ids.json", d / "manifest.json"]
    if not all(f.is_file() for f in files):
        return None
    return DenseIndex(faiss.read_index(str(files[0])), json.loads(files[1].read_text(encoding="utf-8")),
                      json.loads(files[2].read_text(encoding="utf-8")))


def load_or_build(docs: dict[str, Doc], embedder: Embedder, settings: Settings,
                  directory: str | Path | None = None) -> tuple[DenseIndex, bool]:
    """Returns (index, rebuilt). A stale manifest triggers a rebuild."""
    expected = make_manifest(embedder.name, settings, corpus_hash(docs))
    if directory is not None:
        existing = load_index(directory)
        if existing is not None and existing.manifest == expected:
            return existing, False
    index = build_index(docs, embedder, settings)
    if directory is not None:
        save_index(index, directory)
    return index, True
