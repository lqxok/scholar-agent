"""ScholarAgent FastAPI 演示工作台后端。

一条命令即可在本地启动完整交互工作台：
  .venv\\Scripts\\python.exe -m uvicorn scholar_agent.web_app:app --app-dir src --port 8008
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .cleaning import CSV_FIELD_SIZE_LIMIT
from .llm import OpenAICompatibleLLM
from .rag import HybridLiteratureRAG, load_core_papers
from .search_agent import run_search_agent

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_INDEX = Path(__file__).with_name("static") / "index.html"
DEDUP_GOLD_PATH = PROJECT_ROOT / "data" / "raw" / "dedup_747.csv"
SEARCH_DEMO_PATH = PROJECT_ROOT / "data" / "processed" / "search_agent_demo.json"


class RAGSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=15)
    mode: Literal["bm25", "vector", "hybrid"] = "hybrid"


class RAGAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=10)
    mode: Literal["bm25", "vector", "hybrid"] = "hybrid"


class SearchAgentRequest(BaseModel):
    topic: str = Field(min_length=2, max_length=300)
    max_rounds: int = Field(default=2, ge=1, le=3)
    max_per_source: int = Field(default=8, ge=3, le=15)
    use_cached_demo: bool = False


class HITLDecisionRequest(BaseModel):
    paper_id: str = Field(min_length=1)
    decision: Literal["A", "C", "D"]


def _load_boundary_b_samples(limit: int = 12) -> list[dict]:
    if not DEDUP_GOLD_PATH.exists():
        return []
    csv.field_size_limit(CSV_FIELD_SIZE_LIMIT)
    samples: list[dict] = []
    with DEDUP_GOLD_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("final_pre") or "").strip().upper() == "B":
                samples.append(
                    {
                        "paper_id": str(row["_g"]).strip(),
                        "title": (row.get("title") or "").strip(),
                        "year": (row.get("year") or "").strip(),
                        "sources": (row.get("sources") or "").strip(),
                        "abstract": (row.get("abstract") or "").strip()[:500],
                        "gold_final": (row.get("final_current") or "").strip().upper(),
                    }
                )
                if len(samples) >= limit:
                    break
    return samples


def create_app() -> FastAPI:
    app = FastAPI(title="ScholarAgent 科研文献深检与 RAG 综述工作台")

    core_papers = load_core_papers(DEDUP_GOLD_PATH, only_a=True) if DEDUP_GOLD_PATH.exists() else []
    rag_engine = HybridLiteratureRAG(core_papers, cache_dir=PROJECT_ROOT / "data" / "processed")
    boundary_samples = _load_boundary_b_samples(limit=12)
    hitl_decisions: dict[str, str] = {}

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "core_papers": len(core_papers),
            "rag_chunks": len(rag_engine.chunks),
            "embedding_model": rag_engine.embedder.model_name,
            "embedding_dim": rag_engine.embedding_dim,
        }

    @app.get("/api/overview")
    def overview() -> dict[str, object]:
        cached_search = None
        if SEARCH_DEMO_PATH.exists():
            cached_search = json.loads(SEARCH_DEMO_PATH.read_text(encoding="utf-8"))
        return {
            "pipeline_stats": {
                "raw_records": 990,
                "dedup_unique": 746,
                "core_a_papers": len(core_papers),
                "rag_chunks": len(rag_engine.chunks),
                "fake_dois_filtered": 290,
                "shifted_abstracts_rescued": 155,
                "dedup_f1": "99.80%",
                "screening_hitl_recall": "100.0%",
                "screening_hitl_f1": "85.7%",
                "human_effort_saved": "91.7%",
            },
            "boundary_samples": [
                {**item, "user_decision": hitl_decisions.get(item["paper_id"], "")}
                for item in boundary_samples
            ],
            "cached_search_demo": cached_search,
        }

    @app.post("/api/rag/search")
    def rag_search(req: RAGSearchRequest) -> dict[str, object]:
        hits = rag_engine.search(req.query, top_k=req.top_k, mode=req.mode)
        return {
            "query": req.query,
            "embedding_model": rag_engine.embedder.model_name,
            "mode": req.mode,
            "hits": [asdict(h) for h in hits],
        }

    @app.post("/api/rag/ask")
    def rag_ask(req: RAGAskRequest) -> dict[str, object]:
        try:
            llm = OpenAICompatibleLLM()
            ans = rag_engine.answer_question(req.question, llm=llm, top_k=req.top_k, mode=req.mode)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "question": ans.question,
            "embedding_model": ans.embedding_model,
            "mode": ans.mode,
            "answer": ans.answer,
            "hits": [asdict(h) for h in ans.hits],
            "verification": asdict(ans.verification),
        }

    @app.post("/api/search-agent/run")
    def api_run_search_agent(req: SearchAgentRequest) -> dict[str, object]:
        if req.use_cached_demo and SEARCH_DEMO_PATH.exists():
            return json.loads(SEARCH_DEMO_PATH.read_text(encoding="utf-8"))
        try:
            llm = OpenAICompatibleLLM()
            return run_search_agent(
                topic=req.topic,
                llm=llm,
                max_rounds=req.max_rounds,
                max_per_source=req.max_per_source,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/hitl/decision")
    def save_hitl_decision(req: HITLDecisionRequest) -> dict[str, object]:
        hitl_decisions[req.paper_id] = req.decision
        gold = next((x["gold_final"] for x in boundary_samples if x["paper_id"] == req.paper_id), "")
        return {
            "paper_id": req.paper_id,
            "decision": req.decision,
            "matches_gold": (req.decision == gold) if gold else None,
            "gold_final": gold,
            "reviewed_count": len(hitl_decisions),
        }

    return app


app = create_app()
