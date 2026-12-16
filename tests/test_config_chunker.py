import dataclasses

import pytest

from ragfusion.chunker import chunk_text, chunk_to_doc
from ragfusion.config import SETTINGS, Settings


def test_settings_defaults_and_immutable():
    s = Settings()
    assert s.rrf_k == 60 and s.seed == 1337 and s.host == "127.0.0.1" and s.n_variants == 4
    assert all(o.startswith("http") for o in s.cors_origins)
    with pytest.raises(dataclasses.FrozenInstanceError):
        SETTINGS.rrf_k = 5


def test_empty_and_whitespace():
    assert chunk_text("d", "", 5, 1) == []
    assert chunk_text("d", "   \n\t ", 5, 1) == []
    assert chunk_text("d", "   ", 5, 1, unit="chars") == []


def test_overlap_validation():
    with pytest.raises(ValueError):
        chunk_text("d", "a b c", 3, 3)
    with pytest.raises(ValueError):
        chunk_text("d", "a b c", 3, 4)


def test_shorter_than_one_chunk():
    chunks = chunk_text("d", "one two", 10, 2)
    assert len(chunks) == 1 and chunks[0].text == "one two" and chunks[0].chunk_id == "d#0"


def test_exact_boundaries_and_overlap():
    words = [f"w{i}" for i in range(10)]
    chunks = chunk_text("d", " ".join(words), 4, 1)
    assert [c.text.split() for c in chunks] == [words[0:4], words[3:7], words[6:10]]
    for a, b in zip(chunks, chunks[1:]):
        assert a.text.split()[-1:] == b.text.split()[:1]
    exact = chunk_text("d", " ".join(words[:4]), 4, 1)
    assert len(exact) == 1


def test_chars_cover_text_and_unicode():
    text = "naïve café 😀 日本語 text"
    chunks = chunk_text("d", text, 5, 2, unit="chars")
    rebuilt = chunks[0].text + "".join(c.text[2:] for c in chunks[1:])
    assert rebuilt == text
    for c in chunks:
        c.text.encode("utf-8")  # never splits inside a codepoint


def test_deterministic():
    assert chunk_text("d", "a b c d e f g", 3, 1) == chunk_text("d", "a b c d e f g", 3, 1)


def test_chunk_to_doc_stable_across_sizes():
    text = " ".join(f"t{i}" for i in range(50))
    for size in (5, 12):
        for c in chunk_text("paper#7", text, size, 2):
            assert chunk_to_doc(c.chunk_id) == "paper#7"
