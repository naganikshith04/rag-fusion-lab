"""SQLite store. Every statement is parameterized."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Iterable

from .data import Doc

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, chunk_idx INTEGER NOT NULL, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS expansions (
  key TEXT PRIMARY KEY, model TEXT NOT NULL, digest TEXT NOT NULL, prompt_hash TEXT NOT NULL,
  seed INTEGER NOT NULL, temperature REAL NOT NULL, n INTEGER NOT NULL, query TEXT NOT NULL, variants_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, dataset TEXT NOT NULL, seed INTEGER NOT NULL, model TEXT NOT NULL,
  model_digest TEXT NOT NULL, embedding_model TEXT NOT NULL, corpus_hash TEXT NOT NULL,
  fallback_rate REAL NOT NULL, header_json TEXT NOT NULL, report_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS results (
  run_id TEXT NOT NULL, question_id TEXT NOT NULL, strategy TEXT NOT NULL, ranked_json TEXT NOT NULL,
  latency_json TEXT NOT NULL, llm_calls INTEGER NOT NULL, PRIMARY KEY (run_id, question_id, strategy));
CREATE TABLE IF NOT EXISTS variants (
  run_id TEXT NOT NULL, question_id TEXT NOT NULL, idx INTEGER NOT NULL, text TEXT NOT NULL,
  cosine REAL NOT NULL, PRIMARY KEY (run_id, question_id, idx));
"""


def expansion_key(model: str, digest: str, prompt_hash: str, seed: int, temperature: float, n: int) -> str:
    raw = json.dumps([model, digest, prompt_hash, seed, temperature, n])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.RLock()
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def _exec(self, sql: str, params: tuple = ()):
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def _all(self, sql: str, params: tuple = ()) -> list[tuple]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # docs and chunks
    def put_docs(self, docs: Iterable[Doc]) -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO docs (doc_id, title, text) VALUES (?, ?, ?)",
                [(d.doc_id, d.title, d.text) for d in docs],
            )
            self._conn.commit()

    def get_docs(self) -> dict[str, Doc]:
        return {r[0]: Doc(r[0], r[1], r[2]) for r in self._all("SELECT doc_id, title, text FROM docs")}

    def put_chunks(self, chunks) -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO chunks (chunk_id, doc_id, chunk_idx, text) VALUES (?, ?, ?, ?)",
                [(c.chunk_id, c.doc_id, c.chunk_idx, c.text) for c in chunks],
            )
            self._conn.commit()

    def count(self, table: str) -> int:
        if table not in ("docs", "chunks", "expansions", "runs", "results", "variants"):
            raise ValueError("unknown table")
        return self._all(f"SELECT COUNT(*) FROM {table}")[0][0]

    # expansion cache
    def get_expansion(self, key: str) -> list[str] | None:
        rows = self._all("SELECT variants_json FROM expansions WHERE key = ?", (key,))
        return json.loads(rows[0][0]) if rows else None

    def put_expansion(self, key: str, *, model: str, digest: str, prompt_hash: str, seed: int,
                      temperature: float, n: int, query: str, variants: list[str]) -> None:
        self._exec(
            "INSERT OR REPLACE INTO expansions (key, model, digest, prompt_hash, seed, temperature, n, query, variants_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (key, model, digest, prompt_hash, seed, temperature, n, query, json.dumps(variants, ensure_ascii=False)),
        )

    def export_expansions(self, path: str | Path) -> int:
        rows = self._all(
            "SELECT key, model, digest, prompt_hash, seed, temperature, n, query, variants_json FROM expansions ORDER BY key")
        keys = ("key", "model", "digest", "prompt_hash", "seed", "temperature", "n", "query", "variants")
        payload = [dict(zip(keys, r[:-1] + (json.loads(r[-1]),))) for r in rows]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        return len(payload)

    def import_expansions(self, path: str | Path) -> int:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for e in payload:
            self.put_expansion(e["key"], model=e["model"], digest=e["digest"], prompt_hash=e["prompt_hash"],
                               seed=e["seed"], temperature=e["temperature"], n=e["n"], query=e["query"],
                               variants=e["variants"])
        return len(payload)

    # runs
    def save_run(self, run_id: str, header: dict, report: dict, rows: list[dict], variant_rows: list[dict]) -> None:
        with self._lock:
            c = self._conn
            for table in ("results", "variants"):
                c.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))
            c.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            c.execute(
                "INSERT INTO runs (run_id, dataset, seed, model, model_digest, embedding_model, corpus_hash,"
                " fallback_rate, header_json, report_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, header["dataset"], header["seed"], header["model"], header["model_digest"],
                 header["embedding_model"], header["corpus_hash"], header["fallback_rate"],
                 json.dumps(header, sort_keys=True), json.dumps(report, sort_keys=True)),
            )
            c.executemany(
                "INSERT INTO results (run_id, question_id, strategy, ranked_json, latency_json, llm_calls)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                [(run_id, r["question_id"], r["strategy"], json.dumps(r["ranked"]), json.dumps(r["latency"]), r["llm_calls"])
                 for r in rows],
            )
            c.executemany(
                "INSERT INTO variants (run_id, question_id, idx, text, cosine) VALUES (?, ?, ?, ?, ?)",
                [(run_id, v["question_id"], v["idx"], v["text"], v["cosine"]) for v in variant_rows],
            )
            c.commit()

    def list_runs(self) -> list[dict]:
        cols = ("run_id", "dataset", "seed", "model", "model_digest", "embedding_model", "corpus_hash", "fallback_rate")
        rows = self._all(f"SELECT {', '.join(cols)} FROM runs ORDER BY run_id")
        return [dict(zip(cols, r)) for r in rows]

    def get_run(self, run_id: str) -> dict | None:
        rows = self._all("SELECT report_json FROM runs WHERE run_id = ?", (run_id,))
        return json.loads(rows[0][0]) if rows else None

    def run_results(self, run_id: str) -> list[dict]:
        rows = self._all(
            "SELECT question_id, strategy, ranked_json, latency_json, llm_calls FROM results WHERE run_id = ?"
            " ORDER BY question_id, strategy", (run_id,))
        return [{"question_id": r[0], "strategy": r[1], "ranked": json.loads(r[2]),
                 "latency": json.loads(r[3]), "llm_calls": r[4]} for r in rows]
