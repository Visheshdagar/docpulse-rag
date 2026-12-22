"""Main orchestrator tying chunking, indexing, retrieval, and grounded generation."""

from __future__ import annotations

import re
import time
from pathlib import Path

from .chunker import chunk_document
from .config import Settings
from .generator import generate_answer
from .models import Chunk, DocumentInput, QueryResponse, RetrievalMode
from .retrieval import HybridRetriever


def _extract_title(content: str, fallback: str) -> str:
    for line in content.splitlines():
        match = re.match(r"^#\s+(.+?)\s*$", line)
        if match:
            return match.group(1).strip()
    return fallback.replace("_", " ").replace("-", " ").title()


class DocPulseEngine:
    """Stateful in-memory RAG engine with dynamic document ingestion."""

    def __init__(self, settings: Settings | None = None, load_default_corpus: bool = True) -> None:
        self.settings = settings or Settings()
        self.retriever = HybridRetriever(rrf_k=self.settings.rrf_k)
        self._documents: dict[str, DocumentInput] = {}
        self._chunks: list[Chunk] = []

        if load_default_corpus and self.settings.docs_dir.exists():
            self.load_directory(self.settings.docs_dir)

    def load_directory(self, directory: Path) -> int:
        count = 0
        for path in sorted(directory.glob("*.md")):
            raw = path.read_text(encoding="utf-8")
            doc_id = path.stem
            title = _extract_title(raw, doc_id)
            self._documents[doc_id] = DocumentInput(doc_id=doc_id, title=title, content=raw, tags=["handbook"])
            count += 1
        self._rebuild_index()
        return count

    def ingest(self, doc: DocumentInput) -> int:
        self._documents[doc.doc_id] = doc
        self._rebuild_index()
        return sum(1 for c in self._chunks if c.doc_id == doc.doc_id)

    def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self._documents:
            return False
        del self._documents[doc_id]
        self._rebuild_index()
        return True

    def _rebuild_index(self) -> None:
        chunks: list[Chunk] = []
        for doc in self._documents.values():
            chunks.extend(
                chunk_document(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    content=doc.content,
                    tags=doc.tags,
                    chunk_size_words=self.settings.chunk_size_words,
                    chunk_overlap_words=self.settings.chunk_overlap_words,
                )
            )
        self._chunks = chunks
        self.retriever.index(chunks)

    def list_documents(self) -> list[dict[str, object]]:
        summary: list[dict[str, object]] = []
        for doc_id, doc in sorted(self._documents.items()):
            doc_chunks = [c for c in self._chunks if c.doc_id == doc_id]
            summary.append(
                {
                    "doc_id": doc_id,
                    "title": doc.title,
                    "tags": doc.tags,
                    "chunk_count": len(doc_chunks),
                    "word_count": sum(c.word_count for c in doc_chunks),
                }
            )
        return summary

    def stats(self) -> dict[str, object]:
        return {
            "document_count": len(self._documents),
            "chunk_count": len(self._chunks),
            "vocabulary_size": len(self.retriever._idf),
            "chunk_size_words": self.settings.chunk_size_words,
            "chunk_overlap_words": self.settings.chunk_overlap_words,
            "rrf_k": self.settings.rrf_k,
            "default_provider": self.settings.llm_provider,
        }

    def query(self, question: str, top_k: int = 3, mode: RetrievalMode = "hybrid") -> QueryResponse:
        start = time.perf_counter()
        retrieved = self.retriever.search(question, top_k=top_k, mode=mode)
        answer, citations, confidence, abstained, used_provider = generate_answer(
            question=question,
            chunks=retrieved,
            min_confidence=self.settings.min_confidence,
            provider=self.settings.llm_provider,
            openai_api_key=self.settings.openai_api_key,
            gemini_api_key=self.settings.gemini_api_key,
            model=self.settings.llm_model,
        )
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return QueryResponse(
            question=question,
            mode=mode,
            answer=answer,
            confidence=confidence,
            abstained=abstained,
            provider=used_provider,
            latency_ms=latency_ms,
            citations=citations,
            retrieved_chunks=retrieved,
        )
