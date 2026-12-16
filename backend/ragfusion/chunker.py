"""Fixed-size chunker with overlap and a chunk -> document mapping."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_idx: int
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}#{self.chunk_idx}"


def chunk_to_doc(chunk_id: str) -> str:
    """Map a chunk id back to its document id (doc ids may contain '#')."""
    return chunk_id.rsplit("#", 1)[0]


def chunk_text(doc_id: str, text: str, size: int, overlap: int, unit: str = "words") -> list[Chunk]:
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    if unit not in ("words", "chars"):
        raise ValueError("unit must be 'words' or 'chars'")

    if unit == "words":
        units = text.split()
    else:
        stripped = text.strip()
        units = list(stripped) if stripped else []
    if not units:
        return []

    sep = " " if unit == "words" else ""
    step = size - overlap
    chunks: list[Chunk] = []
    start = 0
    while True:
        end = min(start + size, len(units))
        chunks.append(Chunk(doc_id, len(chunks), sep.join(units[start:end])))
        if end >= len(units):
            break
        start += step
    return chunks
