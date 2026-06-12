
"""
FastAPI Server
Exposes the RAG pipeline as a REST API for integration into any Python stack.

Endpoints
---------
POST /index          — index a directory or list of files
POST /query          — ask a question, get a grounded answer
GET  /query/stream   — streaming answer (SSE)
POST /documents/add  — incrementally add more documents
GET  /health         — liveness check
GET  /stats          — pipeline statistics

Run
---
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator, List, Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import RAGConfig
from rag.pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── global pipeline instance ─────────────────────────────────────────────────
_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised. Call /index first.")
    return _pipeline


# ── lifespan (auto-load saved index if present) ──────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    cfg = RAGConfig()
    try:
        cfg.validate()
    except ValueError as e:
        logger.warning("RAGConfig validation failed at startup: %s", e)
        yield
        return

    _pipeline = RAGPipeline(cfg)

    # If a saved index exists, load it automatically
    from rag.vector_store import VectorStore
    if VectorStore.exists(cfg.vector_store.persist_path):
        logger.info("Auto-loading saved index from %s", cfg.vector_store.persist_path)
        _pipeline.build(source=cfg.vector_store.persist_path, force_rebuild=False)

    yield
    logger.info("Shutting down RAG pipeline")


# ── app ────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="RAG API",
    description="Retrieval-Augmented Generation service powered by Claude",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── request / response models ─────────────────────────────────────────────────

class IndexRequest(BaseModel):
    source: str = Field(..., description="Path to a directory or comma-separated file paths")
    force_rebuild: bool = Field(False, description="Re-index even if a saved index exists")


class IndexResponse(BaseModel):
    status: str
    chunk_count: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: Optional[int] = Field(None, ge=1, le=20)
    conversation_history: Optional[List[dict]] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    model: str
    input_tokens: int
    output_tokens: int
    context_chunks: int


class AddDocumentsRequest(BaseModel):
    source: str = Field(..., description="Directory path or comma-separated file paths")


class StatsResponse(BaseModel):
    chunk_count: int
    embedding_model: str
    generator_model: str
    index_type: str
    persist_path: str


# ── endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "pipeline_ready": _pipeline is not None and _pipeline.chunk_count > 0}


@app.get("/stats", response_model=StatsResponse)
async def stats():
    p = get_pipeline()
    cfg = p.config
    return StatsResponse(
        chunk_count=p.chunk_count,
        embedding_model=cfg.embedding.model_name,
        generator_model=cfg.generator.model,
        index_type=cfg.vector_store.index_type,
        persist_path=cfg.vector_store.persist_path,
    )


@app.post("/index", response_model=IndexResponse)
async def index(req: IndexRequest, background_tasks: BackgroundTasks):
    """
    Index documents from a directory or file list.
    Heavy operation — runs synchronously for simplicity.
    For async indexing, offload to a task queue (Celery/ARQ).
    """
    global _pipeline
    cfg = RAGConfig()
    try:
        cfg.validate()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    _pipeline = RAGPipeline(cfg)

    # Support comma-separated file paths or a directory
    source_str = req.source.strip()
    if "," in source_str:
        source = [s.strip() for s in source_str.split(",")]
    else:
        source = source_str

    try:
        _pipeline.build(source=source, force_rebuild=req.force_rebuild)
    except Exception as exc:
        logger.exception("Index failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return IndexResponse(status="indexed", chunk_count=_pipeline.chunk_count)


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """Ask a question and get a grounded answer."""
    p = get_pipeline()
    try:
        response = p.query(
            question=req.question,
            top_k=req.top_k,
            conversation_history=req.conversation_history,
        )
    except Exception as exc:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return QueryResponse(
        answer=response.answer,
        sources=response.sources,
        model=response.model,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        context_chunks=response.context_chunks,
    )


@app.get("/query/stream")
async def query_stream(question: str, top_k: int = 5):
    """
    Server-Sent Events streaming endpoint.
    Connect with EventSource in the browser or httpx in Python.
    """
    p = get_pipeline()

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            for token in p.stream_query(question, top_k=top_k):
                yield f"data: {token}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            yield f"data: [ERROR] {exc}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/documents/add", response_model=IndexResponse)
async def add_documents(req: AddDocumentsRequest):
    """Incrementally add new documents without rebuilding the full index."""
    p = get_pipeline()
    source_str = req.source.strip()
    source = [s.strip() for s in source_str.split(",")] if "," in source_str else source_str

    try:
        p.add_documents(source)
    except Exception as exc:
        logger.exception("add_documents failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return IndexResponse(status="documents added", chunk_count=p.chunk_count)