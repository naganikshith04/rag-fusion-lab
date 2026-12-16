"""Dataset loading and seeded question sampling (plain json/csv, no beir)."""

from __future__ import annotations

import csv
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path


class DataError(Exception):
    pass


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        return f"{self.title}. {self.text}" if self.title else self.text


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise DataError(f"missing file: {path}. Run `python scripts/fetch_data.py` first.")
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DataError(f"{path}:{n}: invalid JSON ({exc.msg})") from exc
    return rows


def load_corpus_file(path: str | Path, prefix: str = "") -> dict[str, Doc]:
    docs = {}
    for row in _read_jsonl(Path(path)):
        doc_id = prefix + str(row["_id"])
        docs[doc_id] = Doc(doc_id, str(row.get("title", "")), str(row.get("text", "")))
    return docs


def load_queries(path: str | Path) -> dict[str, str]:
    return {str(r["_id"]): str(r["text"]) for r in _read_jsonl(Path(path))}


def load_qrels(path: str | Path) -> dict[str, set[str]]:
    p = Path(path)
    if not p.is_file():
        raise DataError(f"missing file: {p}. Run `python scripts/fetch_data.py` first.")
    qrels: dict[str, set[str]] = {}
    with p.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if len(row) < 3 or not row[2].strip().lstrip("-").isdigit():
                continue
            if int(row[2]) > 0:
                qrels.setdefault(row[0], set()).add(row[1])
    return qrels


REQUIRED_FILES = ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")


def verify_layout(root: str | Path) -> Path:
    root = Path(root)
    missing = [f for f in REQUIRED_FILES if not (root / f).is_file()]
    if missing:
        raise DataError(f"dataset at {root} is missing: {', '.join(missing)}")
    return root


def load_beir(root: str | Path):
    root = verify_layout(root)
    return load_corpus_file(root / "corpus.jsonl"), load_queries(root / "queries.jsonl"), load_qrels(root / "qrels" / "test.tsv")


def load_fixture(directory: str | Path):
    d = Path(directory)
    docs = load_corpus_file(d / "fixture_corpus.jsonl")
    qpath = d / "questions.json"
    if not qpath.is_file():
        raise DataError(f"missing file: {qpath}")
    return docs, json.loads(qpath.read_text(encoding="utf-8"))["questions"]


_WH = {"what", "why", "how", "which", "who", "when", "where", "does", "do", "is", "are", "can"}
_AUX = {"is", "are", "was", "were", "has", "have", "had", "can", "could", "may", "might",
        "will", "would", "does", "do", "did", "causes", "reduces", "increases", "leads"}


def style_tag(text: str) -> str:
    """'terse' = keyword-like (< 7 tokens, no question form, no auxiliary verb);
    anything else is 'well-formed'."""
    tokens = re.findall(r"\w+", text.lower())
    if text.strip().endswith("?") or (tokens and tokens[0] in _WH):
        return "well-formed"
    if len(tokens) >= 7 or any(t in _AUX for t in tokens):
        return "well-formed"
    return "terse"


def sample_questions(queries: dict[str, str], qrels: dict[str, set[str]], n: int = 60,
                     dev_n: int = 20, seed: int = 1337) -> list[dict]:
    eligible = sorted(q for q in qrels if q in queries and qrels[q])
    chosen = random.Random(seed).sample(eligible, min(n, len(eligible)))
    return [
        {"id": q, "text": queries[q], "gold": sorted(qrels[q]), "style": style_tag(queries[q]),
         "split": "dev" if i < dev_n else "heldout"}
        for i, q in enumerate(chosen)
    ]


def write_questions(path: str | Path, questions: list[dict], seed: int) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"seed": seed, "questions": questions}
    p.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def load_questions(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        raise DataError(f"missing file: {p}. Run `python scripts/fetch_data.py` to sample questions.")
    return json.loads(p.read_text(encoding="utf-8"))["questions"]
