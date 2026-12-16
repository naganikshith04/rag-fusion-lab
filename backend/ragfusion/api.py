"""FastAPI service. Dependencies are injected so tests can use fakes."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal

from fastapi import Depends, FastAPI, Path as PathParam, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from .config import Settings, get_settings
from .data import DataError, Doc, load_beir, load_fixture
from .expand import ExpansionUnavailable
from .metrics import classify_pair
from .store import Store
from .strategies import Engine, StrategyUnavailable


class ApiError(Exception):
    def __init__(self, status: int, stage: str, message: str):
        self.status, self.stage, self.message = status, stage, message


@dataclass
class AppDeps:
    engine: Engine
    store: Store
    docs: dict[str, Doc]
    questions: list[dict] = field(default_factory=list)
    expander: object = None
    embedding_model: str = ""


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    strategy: Literal["A", "B", "C", "D", "E", "F"] = "C"
    k: int = Field(default=10, ge=1, le=50)
    n_variants: int = Field(default=4, ge=0, le=6)
    rrf_k: int | None = Field(default=None, ge=1, le=1000)

    @field_validator("query")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v


def load_default_deps(settings: Settings) -> AppDeps:
    """Build the engine from environment configuration."""
    from .stack import build_stack

    corpus = os.environ.get("RAGFUSION_CORPUS", "fixture")
    data_dir = Path(os.environ.get("RAGFUSION_DATA_DIR", "data"))
    store = Store(os.environ.get("RAGFUSION_DB", str(data_dir / "ragfusion.sqlite")))
    if corpus == "scifact":
        docs, _, _ = load_beir(data_dir / "scifact")
        from .data import load_questions
        questions = load_questions("eval/questions.json")
    else:
        docs, questions = load_fixture(Path("fixtures"))
    if os.environ.get("RAGFUSION_OFFLINE", "0") == "1":
        from .fakes import FakeEmbedder, ScriptedExpander
        embedder, expander = FakeEmbedder(), ScriptedExpander()
        index_dir = None
    else:
        from .expand import OllamaExpander
        from .index import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder(settings.embedding_model)
        expander = OllamaExpander(store, settings.ollama_model, url=settings.ollama_url, seed=settings.seed,
                                  timeout=settings.ollama_timeout, embedder=embedder, strict=True, settings=settings)
        index_dir = data_dir / "index" / corpus
    stack = build_stack(docs, embedder, expander, settings, index_dir=index_dir)
    return AppDeps(stack.engine, store, docs, questions, expander, embedder.name)


def create_app(deps_factory: Callable[[Settings], AppDeps] | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="rag-fusion-lab", version="1.0.0")
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                       allow_methods=["GET", "POST"], allow_headers=["content-type"])
    state: dict = {"deps": None}

    def get_deps() -> AppDeps:
        if state["deps"] is None:
            try:
                state["deps"] = (deps_factory or load_default_deps)(settings)
            except (DataError, FileNotFoundError, ValueError) as exc:
                raise ApiError(503, "index_missing", f"Index is not available: {exc}") from exc
        return state["deps"]

    @app.exception_handler(ApiError)
    async def api_error_handler(_: Request, exc: ApiError):
        return JSONResponse(status_code=exc.status, content={"error": {"stage": exc.stage, "message": exc.message}})

    @app.get("/health")
    async def health(deps: AppDeps = Depends(get_deps)):
        ping = getattr(deps.expander, "ping", None)
        ollama_ok = bool(await run_in_threadpool(ping)) if ping else False
        return {"status": "ok", "ollama": {"reachable": ollama_ok, "model": getattr(deps.expander, "model", "")},
                "index": {"ready": True, "n_docs": len(deps.docs), "n_chunks": deps.engine.index.n_chunks,
                          "embedding_model": deps.embedding_model}}

    @app.get("/questions")
    async def questions(deps: AppDeps = Depends(get_deps)):
        return {"questions": deps.questions}

    @app.post("/search")
    async def search(req: SearchRequest, deps: AppDeps = Depends(get_deps)):
        try:
            res = await asyncio.wait_for(
                run_in_threadpool(deps.engine.run, req.strategy, req.query, n_variants=req.n_variants,
                                  top_k=req.k, rrf_k=req.rrf_k),
                timeout=settings.ollama_timeout + 10)
        except ExpansionUnavailable as exc:
            raise ApiError(503, "ollama_unreachable",
                           f"Ollama unreachable: start `ollama serve`, or run with 0 variants. ({exc})") from exc
        except StrategyUnavailable as exc:
            raise ApiError(400, "strategy_unavailable", str(exc)) from exc
        except asyncio.TimeoutError as exc:
            raise ApiError(504, "timeout", "The search timed out.") from exc

        def title(d: str) -> str:
            return deps.docs[d].title if d in deps.docs else ""

        shown = {d for lst in res.lists for d in lst[:20]} | set(res.ranking)
        return {
            "query": req.query, "strategy": req.strategy, "k": req.k, "rrf_k": req.rrf_k or settings.rrf_k,
            "results": [{"rank": i, "doc_id": d, "title": title(d),
                         "snippet": (deps.docs[d].text[:240] if d in deps.docs else ""),
                         "score": res.scores.get(d, 0.0)} for i, d in enumerate(res.ranking, start=1)],
            "lists": [{"label": lab, "ranking": lst[:20]} for lab, lst in zip(res.list_labels, res.lists)],
            "variants": [{"text": t, "cosine": c} for t, c in zip(res.variants, res.cosines)],
            "contributions": {d: res.contributions[d] for d in res.ranking if d in res.contributions},
            "titles": {d: title(d) for d in shown},
            "timings_ms": res.timings_ms, "llm_calls": res.llm_calls, "fallback": res.fallback,
        }

    @app.get("/eval/runs")
    async def eval_runs(deps: AppDeps = Depends(get_deps)):
        return {"runs": deps.store.list_runs()}

    @app.get("/eval/runs/{run_id}")
    async def eval_run(run_id: str = PathParam(pattern=r"^[A-Za-z0-9._@-]{1,120}$"),
                       filter: Literal["rescued", "broken", "tie"] | None = None,
                       arm: str = Query(default="C", pattern=r"^[A-F](@[0-9]+)?$"),
                       deps: AppDeps = Depends(get_deps)):
        report = deps.store.get_run(run_id)
        if report is None:
            raise ApiError(404, "run_not_found", f"No run named {run_id}.")
        if filter is not None:
            keep = []
            for q in report["questions"]:
                if arm not in q["arms"]:
                    continue
                kind = {"win": "rescued", "loss": "broken", "tie": "tie"}[
                    classify_pair(q["arms"]["A"]["recall@5"], q["arms"][arm]["recall@5"])]
                if kind == filter:
                    keep.append(q)
            report = {**report, "questions": keep, "filter": {"kind": filter, "arm": arm}}
        return report

    return app


app = create_app()
