"""Query expansion through a local Ollama model, with SQLite cache and fallback.

Only the user query is placed in the prompt: no gold documents, no retrieved text.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Protocol

import httpx

from .config import Settings
from .store import Store, expansion_key
from .vectors import l2_normalize


class ExpansionUnavailable(RuntimeError):
    """Ollama could not be reached (only raised in strict mode)."""


@dataclass
class ExpansionResult:
    variants: list[str] = field(default_factory=list)
    cached: bool = False
    fallback: bool = False
    llm_calls: int = 0


class Expander(Protocol):
    model: str
    digest: str
    requests: int
    fallbacks: int

    def expand(self, query: str, n: int) -> ExpansionResult: ...
    def ping(self) -> bool: ...


SYSTEM_PROMPT = (
    "You rewrite search queries for a scientific retrieval system. "
    "Given one query, write different paraphrases that keep its meaning but vary the wording. "
    "Answer with JSON only."
)
SCHEMA = {
    "type": "object",
    "properties": {"variants": {"type": "array", "items": {"type": "string"}}},
    "required": ["variants"],
}
_CONNECTION_ERRORS = (OSError, httpx.TransportError)


def build_messages(query: str, n: int) -> list[dict]:
    user = f"Write {n} paraphrases of this query as JSON {{\"variants\": [...]}}.\nQuery: {query}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def prompt_hash(query: str, n: int) -> str:
    return hashlib.sha256(json.dumps(build_messages(query, n), sort_keys=True).encode("utf-8")).hexdigest()


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def parse_variants(content: str) -> list:
    data = json.loads(content)
    if isinstance(data, dict):
        data = data.get("variants")
    if not isinstance(data, list):
        raise ValueError("expected a JSON list of variants")
    return data


def clean_variants(raw: list, original: str, n: int, embedder=None, ratio: float = 0.92,
                   max_cosine: float = 0.985) -> list[str]:
    seen = [normalize(original)]
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        text = item.strip()
        norm = normalize(text)
        if not norm:
            continue
        if any(norm == s or SequenceMatcher(None, norm, s).ratio() >= ratio for s in seen):
            continue
        out.append(text)
        seen.append(norm)
        if len(out) >= n:
            break
    if embedder is not None and out:
        vecs = l2_normalize(embedder.encode([original] + out, is_query=True))
        kept_vecs = [vecs[0]]
        kept: list[str] = []
        for text, vec in zip(out, vecs[1:]):
            if max(float(vec @ kv) for kv in kept_vecs) >= max_cosine:
                continue
            kept.append(text)
            kept_vecs.append(vec)
        out = kept
    return out


def supports_think(chat_callable: Any) -> bool:
    """True when the installed client's chat() accepts the `think` flag (Qwen3 thinking mode)."""
    try:
        return "think" in inspect.signature(chat_callable).parameters
    except (TypeError, ValueError):
        return False


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class OllamaExpander:
    def __init__(self, store: Store, model: str, *, client: Any = None, url: str = "http://127.0.0.1:11434",
                 seed: int = 1337, temperature: float = 0.0, timeout: float = 120.0, embedder=None,
                 strict: bool = False, settings: Settings | None = None):
        self.store, self.model, self.seed, self.temperature = store, model, seed, temperature
        self.embedder, self.strict = embedder, strict
        s = settings or Settings()
        self.ratio, self.max_cosine = s.near_copy_ratio, s.near_copy_cosine
        if client is None:
            import ollama

            client = ollama.Client(host=url, timeout=timeout)
        self.client = client
        self._digest: str | None = None
        self.calls = self.requests = self.fallbacks = self.cache_hits = 0

    @property
    def digest(self) -> str:
        if self._digest is None:
            self._digest = self._resolve_digest()
        return self._digest

    def _resolve_digest(self) -> str:
        try:
            for m in _get(self.client.list(), "models", []) or []:
                name = _get(m, "model") or _get(m, "name")
                if name in (self.model, f"{self.model}:latest"):
                    return str(_get(m, "digest", "unknown"))
        except Exception:
            return "unknown"
        return "unknown"

    def ping(self) -> bool:
        try:
            self.client.list()
            return True
        except Exception:
            return False

    def _fallback(self) -> ExpansionResult:
        self.fallbacks += 1
        return ExpansionResult([], fallback=True)

    def expand(self, query: str, n: int) -> ExpansionResult:
        if n <= 0:
            return ExpansionResult()
        self.requests += 1
        key = expansion_key(self.model, self.digest, prompt_hash(query, n), self.seed, self.temperature, n)
        cached = self.store.get_expansion(key)
        if cached is not None:
            self.cache_hits += 1
            return ExpansionResult(cached, cached=True)
        kwargs: dict[str, Any] = dict(
            model=self.model, messages=build_messages(query, n), format=SCHEMA,
            options={"temperature": self.temperature, "seed": self.seed},
        )
        if supports_think(self.client.chat):
            kwargs["think"] = False
        try:
            self.calls += 1
            resp = self.client.chat(**kwargs)
            content = _get(_get(resp, "message"), "content", "")
            variants = clean_variants(parse_variants(content), query, n, self.embedder, self.ratio, self.max_cosine)
            if not variants:
                raise ValueError("no usable variants")
        except _CONNECTION_ERRORS as exc:
            if self.strict:
                raise ExpansionUnavailable(str(exc)) from exc
            return self._fallback()
        except Exception:
            return self._fallback()
        self.store.put_expansion(key, model=self.model, digest=self.digest, prompt_hash=prompt_hash(query, n),
                                 seed=self.seed, temperature=self.temperature, n=n, query=query, variants=variants)
        return ExpansionResult(variants, llm_calls=1)
