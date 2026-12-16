import json

import pytest

from ragfusion.bm25 import BM25
from ragfusion.fusion import max_score_union, rrf, rrf_breakdown
from ragfusion.metrics import (bootstrap_ci, classify_pair, gold_rank, mrr_at_k, paired_bootstrap,
                               recall_at_k)


def test_arize_example():
    scores = dict(rrf([["B", "C"], ["A", "B"]], k=60))
    assert round(scores["B"], 4) == 0.0325
    assert round(scores["A"], 4) == 0.0164
    assert round(scores["C"], 4) == 0.0161


def test_shared_vectors(root):
    spec = json.loads((root / "fixtures" / "rrf_vectors.json").read_text())
    for case in spec["cases"]:
        got = rrf(case["lists"], case["k"])
        assert [d for d, _ in got] == [d for d, _ in case["expected"]], case["name"]
        for (_, s), (_, e) in zip(got, case["expected"]):
            assert abs(s - e) < spec["tolerance"], case["name"]


def test_single_list_and_duplicates():
    assert [d for d, _ in rrf([["x", "y", "z"]])] == ["x", "y", "z"]
    assert rrf([["a", "a", "b"]]) == rrf([["a", "b"]])


def test_missing_doc_and_k_sweep():
    lists = [["a", "b"], ["c", "a"]]
    for k in (1, 10, 60, 1000):
        scores = dict(rrf(lists, k))
        assert scores["b"] == pytest.approx(1 / (k + 2))
        assert scores["a"] == pytest.approx(1 / (k + 1) + 1 / (k + 2))


def test_k_must_be_positive():
    for k in (0, -3):
        with pytest.raises(ValueError):
            rrf([["a"]], k)


def test_breakdown_sums_to_score():
    lists = [["a", "b", "c"], ["c", "a"]]
    scores = dict(rrf(lists, 60))
    for doc, terms in rrf_breakdown(lists, 60).items():
        assert sum(t["term"] for t in terms) == pytest.approx(scores[doc])


def test_max_score_union():
    out = max_score_union([[("a", 0.9), ("b", 0.8)], [("b", 0.95), ("a", 0.1)]])
    assert out == [("b", 0.95), ("a", 0.9)]


def test_bm25_ranks_matching_doc_first():
    bm = BM25({"d1": "the cat sat on the mat", "d2": "dogs bark loudly", "d3": "cat and dog"})
    assert bm.search("cat mat")[0][0] == "d1"
    assert bm.search("zebra") == []


def test_metrics_known_values():
    ranked = ["x", "g1", "y", "g2"]
    assert recall_at_k(ranked, ["g1", "g2"], 2) == 0.5
    assert recall_at_k(ranked, ["g1", "g2"], 5) == 1.0
    assert recall_at_k(ranked, [], 5) == 0.0
    assert gold_rank(ranked, ["g2"]) == 4
    assert mrr_at_k(ranked, ["g1", "g2"]) == 0.5
    assert mrr_at_k(["a"], ["g"]) == 0.0
    assert mrr_at_k(["a"] * 0 + [f"n{i}" for i in range(10)] + ["g"], ["g"]) == 0.0


def test_bootstrap_deterministic_and_zero_contains():
    a = [0.0, 1.0, 0.5, 1.0, 0.0, 0.25]
    b = [0.5, 1.0, 1.0, 0.0, 0.0, 0.5]
    assert paired_bootstrap(a, b, seed=7) == paired_bootstrap(a, b, seed=7)
    zero = paired_bootstrap(a, a)
    assert zero.contains_zero and zero.mean == 0.0
    assert bootstrap_ci([1.0, 1.0, 1.0]).lo == 1.0
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1, 2])


def test_classify_pair():
    assert classify_pair(0.0, 1.0) == "win"
    assert classify_pair(1.0, 0.5) == "loss"
    assert classify_pair(0.5, 0.5) == "tie"
