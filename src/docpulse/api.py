"""FastAPI HTTP service exposing DocPulse RAG endpoints."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings
from .engine import DocPulseEngine
from .evaluate import run_evaluation
from .models import DocumentInput, EvalReport, QueryRequest, QueryResponse, RetrievalMode

app = FastAPI(
    title="DocPulse RAG API",
    version="1.0.0",
    description=(
        "Hybrid Retrieval-Augmented Generation (Okapi BM25 + TF-IDF Cosine + Reciprocal Rank Fusion) "
        "document QA engine with citation grounding and automated evaluation."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = DocPulseEngine(Settings())


@app.get("/health")
def health() -> dict[str, object]:
    stats = engine.stats()
    return {"status": "ok", "documents": stats["document_count"], "chunks": stats["chunk_count"]}


@app.get("/stats")
def stats() -> dict[str, object]:
    return engine.stats()


@app.get("/documents")
def list_documents() -> dict[str, object]:
    return {"documents": engine.list_documents()}


@app.post("/ingest", status_code=201)
def ingest_document(doc: DocumentInput) -> dict[str, object]:
    chunk_count = engine.ingest(doc)
    return {"doc_id": doc.doc_id, "title": doc.title, "chunks_indexed": chunk_count}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, str]:
    removed = engine.delete_document(doc_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    return {"deleted": doc_id}


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest) -> QueryResponse:
    return engine.query(question=request.question, top_k=request.top_k, mode=request.mode)


@app.get("/evaluate", response_model=EvalReport)
def evaluate(
    mode: RetrievalMode = Query(default="hybrid"),
    top_k: int = Query(default=3, ge=1, le=10),
) -> EvalReport:
    return run_evaluation(engine, mode=mode, top_k=top_k)
