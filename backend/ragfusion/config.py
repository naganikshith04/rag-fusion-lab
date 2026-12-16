"""Single frozen settings object."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 180
    chunk_overlap: int = 30
    chunk_unit: str = "words"
    rrf_k: int = 60
    n_variants: int = 4
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "qwen3:8b"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://127.0.0.1:11434"))
    ollama_timeout: float = 120.0
    temperature: float = 0.0
    seed: int = 1337
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: (_env("WEB_ORIGIN", "http://127.0.0.1:3000"),)
    )
    retrieval_depth: int = 50
    near_copy_ratio: float = 0.92
    near_copy_cosine: float = 0.985


def get_settings() -> Settings:
    return Settings()


SETTINGS = Settings()
