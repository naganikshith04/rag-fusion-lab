import dataclasses

import numpy as np

from ragfusion.config import Settings
from ragfusion.data import Doc
from ragfusion.fakes import FakeEmbedder
from ragfusion.index import build_index, load_or_build
from ragfusion.stack import build_stack
from ragfusion.store import Store, expansion_key


def test_fixture_queries_find_expected_doc(fixture_data, stack):
    _, questions = fixture_data
    emb = FakeEmbedder()
    for q in questions:
        vec = emb.encode([q["text"]], is_query=True)
        top = stack.index.search_vec(vec[0], 3)
        assert top[0][0] == q["gold"][0], q["id"]


def test_k_larger_than_index_and_no_negative_ids(stack):
    vec = FakeEmbedder().encode(["volcano magma"], is_query=True)[0]
    hits = stack.index.search_vec(vec, 500)
    assert len(hits) == len(stack.docs)
    assert len({d for d, _ in hits}) == len(hits)
    assert stack.index.search_vec(vec, 0) == []


def test_doc_level_dedupe_with_small_chunks(fixture_data):
    docs, _ = fixture_data
    s = Settings(chunk_size=8, chunk_overlap=2)
    idx = build_index(docs, FakeEmbedder(), s)
    assert idx.n_chunks > len(docs)
    hits = idx.search_vec(FakeEmbedder().encode(["glucose chloroplast"])[0], 5)
    assert hits[0][0] == "d01" and len({d for d, _ in hits}) == len(hits)


def test_manifest_mismatch_rebuilds(fixture_data, tmp_path):
    docs, _ = fixture_data
    s = Settings()
    _, rebuilt = load_or_build(docs, FakeEmbedder(), s, tmp_path)
    assert rebuilt is True
    _, rebuilt = load_or_build(docs, FakeEmbedder(), s, tmp_path)
    assert rebuilt is False
    _, rebuilt = load_or_build(docs, FakeEmbedder(), dataclasses.replace(s, chunk_size=50, chunk_overlap=5), tmp_path)
    assert rebuilt is True
    changed = dict(docs)
    changed["d01"] = Doc("d01", "x", "different text")
    _, rebuilt = load_or_build(changed, FakeEmbedder(), dataclasses.replace(s, chunk_size=50, chunk_overlap=5), tmp_path)
    assert rebuilt is True


def test_store_round_trips_and_injection_is_inert():
    store = Store()
    evil = "x'); DROP TABLE docs; --"
    store.put_docs([Doc("d1", "T", evil)])
    assert store.get_docs()["d1"].text == evil
    key = expansion_key("m", "dig", "ph", 1, 0.0, 4)
    store.put_expansion(key, model="m", digest="dig", prompt_hash="ph", seed=1, temperature=0.0, n=4,
                        query=evil, variants=[evil, "ok"])
    assert store.get_expansion(key) == [evil, "ok"]
    assert store.get_expansion("nope") is None
    assert store.count("docs") == 1


def test_expansion_export_import(tmp_path):
    a, b = Store(), Store()
    key = expansion_key("m", "d", "p", 1, 0.0, 2)
    a.put_expansion(key, model="m", digest="d", prompt_hash="p", seed=1, temperature=0.0, n=2, query="q", variants=["v"])
    a.export_expansions(tmp_path / "e.json")
    b.import_expansions(tmp_path / "e.json")
    assert b.get_expansion(key) == ["v"]


def test_vectors_are_float32_normalized(stack):
    from ragfusion.vectors import l2_normalize
    v = l2_normalize(np.array([[3.0, 4.0]], dtype=np.float64))
    assert v.dtype == np.float32 and v.flags["C_CONTIGUOUS"] and abs(np.linalg.norm(v) - 1) < 1e-6
    assert build_stack is not None
