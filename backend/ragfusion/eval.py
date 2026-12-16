"""Eval harness: runs every arm over the questions and writes a run + report.

    python -m ragfusion.eval --dataset scifact --seed 1337 --model <ollama tag>
    python -m ragfusion.eval --dry-fixture        # offline, fake components
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from .config import Settings, get_settings
from .data import DataError, load_beir, load_corpus_file, load_fixture, load_questions
from .index import corpus_hash
from .metrics import bootstrap_ci, classify_pair, gold_rank, mrr_at_k, paired_bootstrap, recall_at_k
from .stack import build_stack
from .store import Store
from .strategies import drift_report

DEFAULT_ARMS = ["A", "B", "C", "D", "E", "C@2", "C@6"]
METRICS = ("recall@5", "recall@20", "mrr@10")
ARM_LABELS = {
    "A": "single query (dense)", "B": "variants only, RRF", "C": "original + variants, RRF",
    "D": "original + variants, max-score union", "E": "BM25", "F": "single query + cross-encoder",
}
STORED_DEPTH = 20


class StepClock:
    """Deterministic clock for fixture runs: advances 1 ms per call."""

    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 0.001
        return self.t


def arm_label(arm: str) -> str:
    base, _, n = arm.partition("@")
    return ARM_LABELS[base] + (f", n={n}" if n else "")


def question_metrics(ranking: list[str], gold: list[str]) -> dict:
    return {"recall@5": recall_at_k(ranking, gold, 5), "recall@20": recall_at_k(ranking, gold, 20),
            "mrr@10": mrr_at_k(ranking, gold, 10), "gold_rank": gold_rank(ranking, gold)}


def delta_label(metric: str, mean: float, lo: float, hi: float, n: int) -> str:
    sign = "+" if mean > 0 else ("-" if mean < 0 else "")
    verdict = "Within noise" if lo <= 0.0 <= hi else "Outside noise"
    return f"{sign}{abs(mean):.2f} {metric}. {verdict} on {n} questions."


def _r(x: float) -> float:
    return round(float(x), 6)


def aggregate(questions: list[dict], arms: list[str], seed: int) -> dict:
    n = len(questions)
    out: dict[str, dict] = {}
    base = {m: [q["arms"]["A"][m] for q in questions] for m in METRICS}
    for arm in arms:
        vals = {m: [q["arms"][arm][m] for q in questions] for m in METRICS}
        entry: dict = {"label": arm_label(arm)}
        for m in METRICS:
            entry[m] = bootstrap_ci(vals[m], seed=seed).as_dict()
        entry["delta_vs_A"] = {}
        for m in METRICS:
            iv = paired_bootstrap(base[m], vals[m], seed=seed)
            d = iv.as_dict()
            d["verdict"] = "within noise" if iv.contains_zero else "outside noise"
            d["label"] = delta_label(m, d["mean"], d["lo"], d["hi"], n)
            entry["delta_vs_A"][m] = d
        counts = {"rescued": 0, "broken": 0, "tie": 0}
        for a, b in zip(base["recall@5"], vals["recall@5"]):
            counts[{"win": "rescued", "loss": "broken", "tie": "tie"}[classify_pair(a, b)]] += 1
        entry["counts"] = counts
        lat = [q["arms"][arm]["latency_ms"] for q in questions]
        entry["latency_ms"] = {"p50": _r(np.percentile(lat, 50)), "p95": _r(np.percentile(lat, 95))}
        entry["llm_calls_mean"] = _r(np.mean([q["arms"][arm]["llm_calls"] for q in questions]))
        entry["styles"] = {}
        for style in ("terse", "well-formed"):
            sub = [q["arms"][arm]["recall@5"] for q in questions if q["style"] == style]
            entry["styles"][style] = {"n": len(sub), "recall@5": _r(np.mean(sub)) if sub else None}
        out[arm] = entry
    return out


def _run_id(dataset: str, model: str, digest: str, emb: str, chash: str, seed: int, arms, qids) -> str:
    raw = json.dumps([dataset, model, digest, emb, chash, seed, list(arms), list(qids)])
    slug = re.sub(r"[^A-Za-z0-9.-]+", "-", model).strip("-") or "model"
    return f"{dataset}-{slug}-s{seed}-{hashlib.sha256(raw.encode()).hexdigest()[:8]}"


def run_eval(*, docs, questions, embedder, expander, store: Store, settings: Settings, dataset: str,
             arms: list[str] | None = None, index_dir=None, reranker=None, clock=None,
             out_dir: str | Path | None = None, progress=None) -> dict:
    import time

    arms = list(arms or DEFAULT_ARMS)
    if reranker is not None and "F" not in arms:
        arms.append("F")
    if "A" not in arms:
        arms.insert(0, "A")
    stack = build_stack(docs, embedder, expander, settings, index_dir=index_dir, reranker=reranker,
                        clock=clock or time.perf_counter)
    engine = stack.engine
    store.put_docs(docs.values())

    per_q, rows, variant_rows = [], [], []
    run_variants: dict[str, list[dict]] = {}
    for qi, q in enumerate(questions):
        entry = {"id": q["id"], "text": q["text"], "style": q["style"], "gold": list(q["gold"]), "arms": {}, "variants": []}
        for arm in arms:
            res = engine.run(arm, q["text"], top_k=STORED_DEPTH)
            m = question_metrics(res.ranking, q["gold"])
            entry["arms"][arm] = {"ranking": res.ranking, "latency_ms": res.latency_ms, "llm_calls": res.llm_calls,
                                  **{k: (_r(v) if isinstance(v, float) else v) for k, v in m.items()}}
            rows.append({"question_id": q["id"], "strategy": arm, "ranked": res.ranking,
                         "latency": res.timings_ms, "llm_calls": res.llm_calls})
            if arm == "C":
                entry["variants"] = drift_report(res.text_rankings[0], res.variants, res.text_rankings[1:],
                                                 res.cosines, q["gold"])
        run_variants[q["id"]] = entry["variants"]
        for idx, v in enumerate(entry["variants"]):
            variant_rows.append({"question_id": q["id"], "idx": idx, "text": v["text"], "cosine": v["cosine"]})
        per_q.append(entry)
        if progress:
            progress(qi + 1, len(questions))

    chash = corpus_hash(docs)
    requests = getattr(expander, "requests", 0)
    fallbacks = getattr(expander, "fallbacks", 0)
    run_id = _run_id(dataset, expander.model, expander.digest, embedder.name, chash, settings.seed, arms,
                     [q["id"] for q in questions])
    header = {
        "run_id": run_id, "dataset": dataset, "seed": settings.seed, "model": expander.model,
        "model_digest": expander.digest, "embedding_model": embedder.name, "corpus_hash": chash,
        "n_docs": len(docs), "n_questions": len(questions), "rrf_k": settings.rrf_k,
        "n_variants": settings.n_variants, "chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap,
        "expansion_requests": requests, "expansion_fallbacks": fallbacks,
        "fallback_rate": _r(fallbacks / requests) if requests else 0.0,
    }
    report = {"header": header, "arms": aggregate(per_q, arms, settings.seed), "questions": per_q,
              "notes": ["llm_calls counts one logical call per expansion, even when served from the cache.",
                        "Recall is the fraction of gold documents in the top k; rescued/broken use recall@5 vs arm A."]}
    store.save_run(run_id, header, report, rows, variant_rows)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{run_id}.json").write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        (out / f"{run_id}.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def _ci(d: dict) -> str:
    return f"{d['mean']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def render_markdown(report: dict) -> str:
    h = report["header"]
    lines = [
        f"# Run {h['run_id']}", "",
        f"- dataset: {h['dataset']} ({h['n_docs']} docs, {h['n_questions']} questions)",
        f"- seed: {h['seed']}, RRF k: {h['rrf_k']}, variants: {h['n_variants']}",
        f"- model: {h['model']} (digest {h['model_digest']})",
        f"- embedding model: {h['embedding_model']}, corpus hash: {h['corpus_hash'][:16]}",
        f"- expansion fallback rate: {h['fallback_rate']:.3f} ({h['expansion_fallbacks']}/{h['expansion_requests']})", "",
        "| arm | recall@5 [95% CI] | recall@20 [95% CI] | MRR@10 [95% CI] | rescued / broken / tie | P50 / P95 ms | LLM calls |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, e in report["arms"].items():
        c = e["counts"]
        lines.append(f"| {arm}: {e['label']} | {_ci(e['recall@5'])} | {_ci(e['recall@20'])} | {_ci(e['mrr@10'])} | "
                     f"{c['rescued']} / {c['broken']} / {c['tie']} | {e['latency_ms']['p50']:.1f} / {e['latency_ms']['p95']:.1f} | "
                     f"{e['llm_calls_mean']:.2f} |")
    lines += ["", "## Paired difference vs arm A (recall@5)", ""]
    for arm, e in report["arms"].items():
        if arm != "A":
            lines.append(f"- {arm}: {e['delta_vs_A']['recall@5']['label']}")
    lines += ["", "## Query style split (recall@5)", ""]
    for arm, e in report["arms"].items():
        s = e["styles"]
        lines.append(f"- {arm}: terse {s['terse']['recall@5']} (n={s['terse']['n']}), "
                     f"well-formed {s['well-formed']['recall@5']} (n={s['well-formed']['n']})")
    return "\n".join(lines) + "\n"


def run_dry_fixture(store: Store | None = None, out_dir=None, fixtures_dir: str | Path | None = None) -> dict:
    from .fakes import FakeEmbedder, ScriptedExpander

    fixtures = Path(fixtures_dir) if fixtures_dir else Path(__file__).resolve().parents[2] / "fixtures"
    docs, questions = load_fixture(fixtures)
    return run_eval(docs=docs, questions=questions, embedder=FakeEmbedder(), expander=ScriptedExpander(),
                    store=store or Store(), settings=Settings(), dataset="fixture", clock=StepClock(), out_dir=out_dir)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ragfusion.eval")
    p.add_argument("--dataset", choices=["scifact", "fixture"], default="scifact")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--model", default=None, help="Ollama model tag (default: OLLAMA_MODEL)")
    p.add_argument("--dry-fixture", action="store_true", help="fixture corpus with fake components")
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--split", choices=["all", "dev", "heldout"], default="all")
    p.add_argument("--rerank", action="store_true", help="add arm F if the cross-encoder is cached locally")
    p.add_argument("--pool-nfcorpus", action="store_true", help="add NFCorpus docs as distractors (report recall@20)")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--questions", default="eval/questions.json")
    p.add_argument("--db", default="data/ragfusion.sqlite")
    p.add_argument("--out", default="reports")
    p.add_argument("--import-cache", default=None)
    p.add_argument("--export-cache", default=None)
    args = p.parse_args(argv)

    store = Store(args.db)
    try:
        if args.dry_fixture or args.dataset == "fixture":
            report = run_dry_fixture(store, args.out)
        else:
            from .expand import OllamaExpander
            from .index import SentenceTransformerEmbedder

            settings = Settings(seed=args.seed, ollama_model=args.model or get_settings().ollama_model)
            docs, _, _ = load_beir(Path(args.data_dir) / "scifact")
            if args.pool_nfcorpus:
                docs.update(load_corpus_file(Path(args.data_dir) / "nfcorpus" / "corpus.jsonl", prefix="nf:"))
            questions = load_questions(args.questions)
            if args.split != "all":
                questions = [q for q in questions if q.get("split") == args.split]
            if args.import_cache:
                store.import_expansions(args.import_cache)
            embedder = SentenceTransformerEmbedder(settings.embedding_model)
            expander = OllamaExpander(store, settings.ollama_model, url=settings.ollama_url, seed=settings.seed,
                                      temperature=settings.temperature, timeout=settings.ollama_timeout,
                                      embedder=embedder, settings=settings)
            if not expander.ping():
                print(f"error: Ollama is unreachable at {settings.ollama_url}. Start `ollama serve` and pull "
                      f"{settings.ollama_model}; no numbers were produced.", file=sys.stderr)
                return 2
            reranker = None
            if args.rerank:
                from .strategies import load_reranker_if_available
                reranker = load_reranker_if_available()
            report = run_eval(docs=docs, questions=questions, embedder=embedder, expander=expander, store=store,
                              settings=settings, dataset=args.dataset, arms=args.arms.split(","),
                              index_dir=Path(args.data_dir) / "index" / args.dataset, reranker=reranker,
                              out_dir=args.out)
        if args.export_cache:
            store.export_expansions(args.export_cache)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(render_markdown(report))
    print(f"report written to {args.out}/{report['header']['run_id']}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
