# rag-fusion-lab

A local retrieval lab that asks one question: does multi-query RAG-Fusion actually beat a single query, and by how much? It runs several retrieval arms side by side over the same index, with fixed seeds, cached LLM expansions and paired bootstrap confidence intervals. It is not a chatbot.

Built with AI assistance.

**Expectation up front:** gains from multi-query fusion are likely small, and on 60 questions they may sit inside the noise. The harness reports whatever it measures, including losses.

## What it does

- Expands each query into N paraphrases with a local Ollama model (temperature 0, fixed seed, JSON-schema output, validated and de-duplicated, cached in SQLite, falls back to the original query on any failure).
- Retrieves with exact FAISS search (`IndexFlatIP`, normalized MiniLM embeddings) and collapses chunk hits to documents.
- Runs these arms over the same index:

| arm | description |
|---|---|
| A | single query, dense |
| B | variants only, fused with reciprocal rank fusion (RRF) |
| C | original + variants, RRF (the standard RAG-Fusion form) |
| D | original + variants, naive max-score union |
| E | BM25 (self-written, sanity floor) |
| F | single query + cross-encoder rerank (optional, only if the model is already cached locally) |
| C@2, C@6 | variant-count ablations of C (C is n=4) |

- Serves a FastAPI service and a Next.js "Rank Loom" UI that draws each variant's ranking and the fused ranking, with a scrubbable RRF `k`.
- Writes an eval report with recall@5, recall@20, MRR@10, 95% bootstrap CIs, paired deltas versus arm A, rescued/broken/tie counts, a terse vs well-formed split, P50/P95 latency, LLM calls and the expansion fallback rate.

## Quickstart

Python 3.12 and Node 20.9+.

Offline fixture demo (about 5 minutes, no Ollama, no downloads of data; a 12-document hand-written corpus):

```bash
make setup                      # pip install -r requirements.txt, pip install -e ., npm install
make test                       # pytest + node tests, all offline
python -m ragfusion.eval --dry-fixture      # fake embedder + scripted expander, writes reports/
RAGFUSION_OFFLINE=1 make serve  # API on 127.0.0.1:8000 using fakes
cp web/.env.example web/.env.local
make web                        # UI on http://127.0.0.1:3000
```

Real evaluation (needs Ollama running locally and network access once for the dataset and the embedding model):

```bash
ollama pull qwen3:8b
make eval MODEL=qwen3:8b        # fetch_data.py then python -m ragfusion.eval --dataset scifact --seed 1337 --model qwen3:8b
```

`scripts/fetch_data.py` downloads BEIR SciFact into `data/` (git-ignored), checks the file layout, and samples 60 test queries with seed 1337 into `eval/questions.json` (20 dev, 40 held out; tune only on dev). If Ollama is unreachable the harness exits with an error and writes nothing. To make a run replayable without Ollama, add `--export-cache reports/expansions.json`; replay with `--import-cache`.

Configuration is through environment variables, see [.env.example](.env.example).

## Architecture

```
fixtures/ or data/scifact  ->  chunker  ->  embedder  ->  FAISS IndexFlatIP  (manifest + rebuild on change)
                                                  |
query -> Ollama expander (cache + fallback) -> variants
                                                  v
                  strategies.Engine: A B C D E F  ->  fusion.rrf / max_score_union
                                                  |
                  SQLite store (docs, chunks, expansions, runs, results, variants)
                          |                                   |
              ragfusion.eval -> reports/*.json + .md      FastAPI (/search, /eval/runs, /health)
                                                                 |
                                                       Next.js: Rank Loom (/) and Eval notebook (/eval)
```

Code lives in [backend/ragfusion](backend/ragfusion); tests in [tests](tests); the web app in [web](web).

## Beyond the original

The source article ([Day 39/90](https://dev.to/rimsha_kanwal/day-3990-is-a-single-query-killing-your-rag-system-exploring-multi-query-retrieval-rag-fusion-5fmc)) introduces multi-query retrieval and RAG-Fusion and leaves the comparison as a challenge. This project turns it into a measurement:

- **Measured, not demonstrated.** Document-level recall@5, recall@20 and MRR@10 with bootstrap CIs over a labeled question set, instead of eyeballing answers.
- **Paired analysis.** Each arm is compared with the single-query baseline per question, with rescued / broken / tie counts, so a gain must clear the noise to be called one.
- **Controls the article does not have:** a BM25 floor, a max-score union (what fusion without RRF looks like), variants-only vs original-included, and n=2/4/6 ablations.
- **Drift diagnostics.** Each variant's cosine to the original, plus which gold documents it uniquely found or lost.
- **Cost.** P50/P95 latency per arm and LLM calls per query, so any gain is priced.
- **Reproducible.** Fixed seeds, exact search, cached expansions keyed by model, model digest, prompt hash, seed, temperature and n.
- **Rank Loom UI.** Shows every variant's ranking, threads into the fused order, RRF arithmetic on hover (for example `1/61 + 1/62 = 0.0325`), and the gold document's rank change in words. The eval page gives broken-by-fusion questions the same prominence as rescued ones.

## Evaluation

Method: BEIR SciFact test split, full corpus indexed, 60 questions sampled with seed 1337. Metrics are computed at document level. Multi-gold convention: recall@k is the fraction of gold documents found in the top k (not any-hit); MRR@10 uses the first gold hit and is 0 if none is in the top 10. Confidence intervals come from a seeded numpy bootstrap (2000 resamples) over per-question values; paired deltas bootstrap the per-question differences against arm A. A delta whose CI contains 0 is labelled "within noise". "Rescued" and "broken" compare recall@5 against arm A.

Command to reproduce:

```bash
make eval MODEL=qwen3:8b
```

No real run has been committed yet: there is no report, expansions cache or `eval/questions.json` in this repo, so no results are claimed here. Producing them needs a local Ollama model (`qwen3:8b` plus a smaller one) and network access for the dataset, which were not available when this was last edited. After running `make eval MODEL=qwen3:8b`, copy the table and the paired win/loss counts from the report in `reports/` and commit `reports/` and `eval/questions.json` alongside it.

<!-- results:start -->
No committed run yet.
<!-- results:end -->

The offline fixture run (`--dry-fixture`) uses a hashed bag-of-words embedder and scripted variants. It exercises the pipeline only and says nothing about real retrieval quality.

## Limitations

- **Small sample.** With n=60 questions, differences smaller than roughly 3-5 points of recall are likely noise. Check the CI, not the point estimate.
- **SciFact has about one relevant document per query**, so recall and MRR are close to each other and multi-gold behaviour is barely exercised.
- **RRF was designed to fuse different retrieval systems**, not paraphrases from one embedding model whose lists are highly correlated.
- **One model build and one machine.** Results depend on the exact Ollama model build (digest is recorded in each report) and hardware; `llm_calls` counts one logical call per expansion even when served from the cache.
- **Reranking may erase gains.** A cross-encoder stage may remove any fusion advantage; the optional arm F tests this only if the model is already cached. A paper on this question (Medrano et al., arXiv:2603.02153) is cited from research notes and was not read in full here.
- **Data is not redistributed.** The BEIR dataset license was not verified, so the repo ships only the fetch script and sampled question ids; the fixture corpus is hand-written.
- Dense retrieval uses MiniLM by default; other embedders (bge, e5 query prefixes are supported) may behave differently.

## UI checklist (manual)

Run at 1280 px and 390 px wide: empty, loading and error states reachable (error: stop the API or Ollama); loom scrolls horizontally on narrow screens; k slider works with arrow keys; table view toggle gives a text equivalent; with `prefers-reduced-motion: reduce` nothing animates. A test checks the reduced-motion CSS block and the contrast ratios of ink and muted on the background.

## License

MIT, see [LICENSE](LICENSE).
