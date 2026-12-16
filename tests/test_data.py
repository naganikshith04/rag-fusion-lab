import json

import pytest

from ragfusion.data import (DataError, load_beir, load_qrels, sample_questions, style_tag, verify_layout,
                            write_questions)


def synthetic(tmp_path, n=30):
    root = tmp_path / "scifact"
    (root / "qrels").mkdir(parents=True)
    (root / "corpus.jsonl").write_text(
        "\n".join(json.dumps({"_id": f"D{i}", "title": f"T{i}", "text": f"text {i}"}) for i in range(n)) + "\n")
    (root / "queries.jsonl").write_text(
        "\n".join(json.dumps({"_id": f"Q{i}", "text": f"query number {i} is about things"}) for i in range(n)) + "\n")
    rows = ["query-id\tcorpus-id\tscore"] + [f"Q{i}\tD{i}\t1" for i in range(n)] + ["Q0\tD5\t0"]
    (root / "qrels" / "test.tsv").write_text("\n".join(rows) + "\n")
    return root


def test_same_seed_same_sample_and_bytes(tmp_path):
    docs, queries, qrels = load_beir(synthetic(tmp_path))
    assert len(docs) == 30 and qrels["Q0"] == {"D0"}
    a = sample_questions(queries, qrels, n=10, dev_n=4, seed=1337)
    b = sample_questions(queries, qrels, n=10, dev_n=4, seed=1337)
    c = sample_questions(queries, qrels, n=10, dev_n=4, seed=1)
    assert a == b and a != c
    write_questions(tmp_path / "a.json", a, 1337)
    write_questions(tmp_path / "b.json", b, 1337)
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_dev_and_heldout_disjoint(tmp_path):
    _, queries, qrels = load_beir(synthetic(tmp_path))
    qs = sample_questions(queries, qrels, n=12, dev_n=5)
    dev = {q["id"] for q in qs if q["split"] == "dev"}
    held = {q["id"] for q in qs if q["split"] == "heldout"}
    assert len(dev) == 5 and len(held) == 7 and not dev & held


def test_style_tagger_deterministic():
    assert style_tag("Galileo telescope Jupiter") == "terse"
    assert style_tag("What did Galileo see?") == "well-formed"
    assert style_tag("a b c d e f g h") == "well-formed"
    assert style_tag("x y") == style_tag("x y")


def test_missing_files_raise_clear_error(tmp_path):
    with pytest.raises(DataError, match="corpus.jsonl"):
        verify_layout(tmp_path)
    with pytest.raises(DataError, match="missing file"):
        load_qrels(tmp_path / "nope.tsv")
