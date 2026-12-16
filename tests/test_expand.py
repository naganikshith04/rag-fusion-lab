import json

import pytest

from ragfusion.expand import (ExpansionUnavailable, OllamaExpander, clean_variants, prompt_hash,
                              supports_think)
from ragfusion.store import Store


class FakeClient:
    def __init__(self, content=None, error=None):
        self.content, self.error, self.calls, self.digest = content, error, 0, "sha-1"
        self.kwargs = None

    def list(self):
        return {"models": [{"model": "m:latest", "digest": self.digest}]}

    def chat(self, model, messages, format=None, options=None, think=None):
        self.calls += 1
        self.kwargs = dict(model=model, format=format, options=options, think=think, messages=messages)
        if self.error:
            raise self.error
        return {"message": {"content": self.content}}


def make(content=None, error=None, **kw):
    client = FakeClient(content, error)
    return OllamaExpander(Store(), "m", client=client, **kw), client


def test_valid_json_and_request_options():
    exp, client = make(json.dumps({"variants": ["how plants make sugar", "plant energy from light"]}))
    res = exp.expand("photosynthesis process", 4)
    assert res.variants == ["how plants make sugar", "plant energy from light"] and not res.fallback
    assert client.kwargs["options"] == {"temperature": 0.0, "seed": 1337}
    assert client.kwargs["think"] is False and client.kwargs["format"]["required"] == ["variants"]
    assert "gold" not in json.dumps(client.kwargs["messages"]).lower()


def test_malformed_empty_and_wrong_shape_fall_back():
    for content in ("not json", json.dumps({"variants": []}), json.dumps({"variants": "x"}), json.dumps(5)):
        exp, _ = make(content)
        res = exp.expand("q text", 3)
        assert res.fallback and res.variants == []
        assert exp.fallbacks == 1


def test_duplicates_and_near_copies_dropped():
    out = clean_variants(["What is X?", "alpha beta", "Alpha  beta!", "", "  ", 5, "gamma delta"], "what is x", 5)
    assert out == ["alpha beta", "gamma delta"]
    assert clean_variants(["a b", "c d", "e f"], "orig", 2) == ["a b", "c d"]


def test_timeout_falls_back_and_strict_raises():
    exp, _ = make(error=TimeoutError("slow"))
    assert exp.expand("q", 2).fallback
    strict, _ = make(error=ConnectionError("down"), strict=True)
    with pytest.raises(ExpansionUnavailable):
        strict.expand("q", 2)


def test_cache_hit_makes_no_second_call():
    exp, client = make(json.dumps({"variants": ["one two", "three four"]}))
    first = exp.expand("some query", 2)
    second = exp.expand("some query", 2)
    assert client.calls == 1 and second.cached and second.variants == first.variants and second.llm_calls == 0


def test_cache_key_changes_with_seed_and_digest():
    store = Store()
    content = json.dumps({"variants": ["one two"]})
    c1 = FakeClient(content)
    OllamaExpander(store, "m", client=c1).expand("q", 1)
    OllamaExpander(store, "m", client=c1, seed=7).expand("q", 1)
    c2 = FakeClient(content)
    c2.digest = "sha-2"
    OllamaExpander(store, "m", client=c2).expand("q", 1)
    assert c1.calls == 2 and c2.calls == 1
    assert prompt_hash("q", 1) != prompt_hash("q", 2)


def test_digest_resolved_and_think_flag_exists_in_installed_client():
    exp, _ = make()
    assert exp.digest == "sha-1"
    ollama = pytest.importorskip("ollama")
    assert supports_think(ollama.Client.chat)
