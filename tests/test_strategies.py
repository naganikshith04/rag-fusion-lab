import numpy as np
import pytest

from ragfusion.config import Settings
from ragfusion.fakes import FakeEmbedder, ScriptedExpander
from ragfusion.strategies import Engine, StrategyUnavailable, drift_report, parse_arm


class OneHotEmbedder:
    name = "onehot"

    def __init__(self, table):
        self.table = table

    def encode(self, texts, *, is_query=False):
        out = np.zeros((len(texts), len(self.table)), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i, self.table[t]] = 1.0
        return out


class StubIndex:
    def __init__(self, lists):
        self.lists = lists

    def search_vec(self, vec, k):
        return self.lists[int(np.argmax(vec))][:k]


def stub_engine(lists, script):
    table = {"q": 0, "v1": 1}
    return Engine(StubIndex(lists), OneHotEmbedder(table), ScriptedExpander(script), settings=Settings())


L0 = [("a", 0.9), ("b", 0.8), ("c", 0.1)]
L1 = [("c", 0.99), ("a", 0.5), ("b", 0.4)]


def test_parse_arm():
    assert parse_arm("C@2") == ("C", 2) and parse_arm("A") == ("A", None)
    with pytest.raises(ValueError):
        parse_arm("Z")


def test_c_with_zero_variants_equals_a(stack):
    a = stack.engine.run("A", "volcano magma lava")
    c = stack.engine.run("C", "volcano magma lava", n_variants=0)
    assert c.ranking == a.ranking and c.llm_calls == 0


def test_every_arm_deterministic_with_timing(stack):
    for arm in ("A", "B", "C", "D", "E", "C@2", "C@6"):
        r1 = stack.engine.run(arm, "glucose chloroplast sunlight")
        r2 = stack.engine.run(arm, "glucose chloroplast sunlight")
        assert r1.ranking == r2.ranking and r1.ranking
        assert set(r1.timings_ms) == {"expand", "embed", "search", "fuse"}
    assert stack.engine.run("C", "x glucose").llm_calls == 1
    assert stack.engine.run("E", "x glucose").llm_calls == 0


def test_b_excludes_original_list_and_d_differs_from_c():
    eng = stub_engine({0: L0, 1: L1}, {"q": ["v1"]})
    b = eng.run("B", "q", n_variants=1)
    assert b.list_labels == ["variant 1"] and b.ranking == ["c", "a", "b"]
    c = eng.run("C", "q", n_variants=1)
    d = eng.run("D", "q", n_variants=1)
    assert c.ranking == ["a", "c", "b"] and d.ranking == ["c", "a", "b"]
    assert c.contributions["a"][0]["rank"] == 1


def test_fallback_uses_original_for_b():
    eng = stub_engine({0: L0}, {})
    eng.expander = type("E", (), {"expand": lambda s, q, n: __import__("ragfusion.expand", fromlist=["x"]).ExpansionResult([], fallback=True)})()
    res = eng.run("B", "q", n_variants=3)
    assert res.fallback and res.ranking == ["a", "b", "c"]


def test_f_unavailable_without_reranker(stack):
    with pytest.raises(StrategyUnavailable):
        stack.engine.run("F", "volcano")


def test_drift_flags_unique_recovery_and_loss():
    report = drift_report(["x", "g1", "y"], ["v1", "v2"], [["g2", "x"], ["y", "z"]], [0.8, 0.5], ["g1", "g2"], k=2)
    assert report[0]["unique_found"] == ["g2"] and report[0]["lost"] == ["g1"]
    assert report[1]["unique_found"] == [] and report[1]["lost"] == ["g1"]
