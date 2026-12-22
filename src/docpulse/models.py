"""Pydantic data models for DocPulse RAG API and core engine."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["bm25", "vector", "hybrid"]


class DocumentInput(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=120)
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=10)
    tags: list[str] = Field(default_factory=list)


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    text: str
    word_count: int
    tags: list[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    rank: int
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    text: str
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0


class Citation(BaseModel):
    marker: str
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    excerpt: str
    score: float


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)
    mode: RetrievalMode = "hybrid"


class QueryResponse(BaseModel):
    question: str
    mode: RetrievalMode
    answer: str
    confidence: float
    abstained: bool
    provider: str
    latency_ms: float
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]


class EvalItemResult(BaseModel):
    question: str
    expected_doc_id: str
    predicted_doc_ids: list[str]
    hit_at_1: bool
    hit_at_k: bool
    reciprocal_rank: float
    keyword_coverage: float
    latency_ms: float


class EvalReport(BaseModel):
    mode: RetrievalMode
    top_k: int
    total_queries: int
    recall_at_1: float
    recall_at_k: float
    mrr: float
    avg_keyword_coverage: float
    avg_latency_ms: float
    items: list[EvalItemResult]
