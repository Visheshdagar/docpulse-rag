"""Hybrid lexical + vector retrieval engine (Okapi BM25, TF-IDF cosine, RRF)."""

from __future__ import annotations

import math
import re
from collections import Counter

from .models import Chunk, RetrievalMode, RetrievedChunk

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")

STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "if", "in", "into", "is", "it", "its", "of",
        "on", "or", "our", "should", "that", "the", "their", "them", "this",
        "to", "we", "what", "when", "where", "which", "who", "why", "will", "with",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with light stop-word removal."""
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(text.lower()):
        parts = [raw]
        if "-" in raw or "_" in raw:
            parts.extend(p for p in re.split(r"[-_]", raw) if len(p) > 1)
        for token in parts:
            if token not in STOP_WORDS and len(token) > 1:
                tokens.append(token)
    return tokens


class HybridRetriever:
    """In-memory hybrid retriever combining Okapi BM25 and sublinear TF-IDF cosine."""

    def __init__(self, rrf_k: int = 60, bm25_k1: float = 1.5, bm25_b: float = 0.75) -> None:
        self.rrf_k = rrf_k
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.chunks: list[Chunk] = []
        self._chunk_tokens: list[list[str]] = []
        self._term_freqs: list[Counter[str]] = []
        self._doc_freqs: Counter[str] = Counter()
        self._doc_lengths: list[int] = []
        self._avg_doc_len: float = 0.0
        self._tfidf_vectors: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}

    def index(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        self._chunk_tokens = []
        self._term_freqs = []
        self._doc_freqs = Counter()
        self._doc_lengths = []

        for chunk in self.chunks:
            enriched = f"{chunk.doc_title} {chunk.section} {chunk.text}"
            tokens = tokenize(enriched)
            tf = Counter(tokens)
            self._chunk_tokens.append(tokens)
            self._term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                self._doc_freqs[term] += 1

        n = len(self.chunks)
        self._avg_doc_len = (sum(self._doc_lengths) / n) if n else 0.0

        # Smoothed IDF for TF-IDF vector space
        self._idf = {
            term: math.log((n + 1) / (df + 1)) + 1.0
            for term, df in self._doc_freqs.items()
        }

        self._tfidf_vectors = []
        for tf in self._term_freqs:
            vec = {term: (1.0 + math.log(count)) * self._idf[term] for term, count in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._tfidf_vectors.append({term: v / norm for term, v in vec.items()})

    def _bm25_scores(self, query_tokens: list[str]) -> list[float]:
        n = len(self.chunks)
        if not n or not query_tokens:
            return [0.0] * n
        scores = [0.0] * n
        avg_len = self._avg_doc_len or 1.0

        for term in query_tokens:
            df = self._doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self._term_freqs):
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                dl = self._doc_lengths[i]
                denom = freq + self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * (dl / avg_len))
                scores[i] += idf * ((freq * (self.bm25_k1 + 1.0)) / denom)
        return scores

    def _vector_scores(self, query_tokens: list[str]) -> list[float]:
        n = len(self.chunks)
        if not n or not query_tokens:
            return [0.0] * n
        q_tf = Counter(query_tokens)
        q_vec = {
            term: (1.0 + math.log(count)) * self._idf[term]
            for term, count in q_tf.items()
            if term in self._idf
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0.0:
            return [0.0] * n
        q_vec = {term: v / q_norm for term, v in q_vec.items()}

        scores: list[float] = []
        for doc_vec in self._tfidf_vectors:
            dot = sum(val * doc_vec.get(term, 0.0) for term, val in q_vec.items())
            scores.append(dot)
        return scores

    def search(self, query: str, top_k: int = 3, mode: RetrievalMode = "hybrid") -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        query_tokens = tokenize(query)
        bm25 = self._bm25_scores(query_tokens)
        vector = self._vector_scores(query_tokens)

        n = len(self.chunks)
        bm25_order = sorted(range(n), key=lambda i: bm25[i], reverse=True)
        vector_order = sorted(range(n), key=lambda i: vector[i], reverse=True)

        bm25_ranks = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}
        vector_ranks = {idx: rank for rank, idx in enumerate(vector_order, start=1)}

        rrf = [
            (1.0 / (self.rrf_k + bm25_ranks[i]) if bm25[i] > 0 else 0.0)
            + (1.0 / (self.rrf_k + vector_ranks[i]) if vector[i] > 0 else 0.0)
            for i in range(n)
        ]

        if mode == "bm25":
            primary = bm25
        elif mode == "vector":
            primary = vector
        else:
            primary = rrf

        ranked = sorted(range(n), key=lambda i: (primary[i], vector[i], bm25[i]), reverse=True)[:top_k]

        results: list[RetrievedChunk] = []
        for rank, idx in enumerate(ranked, start=1):
            c = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    rank=rank,
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    doc_title=c.doc_title,
                    section=c.section,
                    text=c.text,
                    score=round(primary[idx], 6),
                    bm25_score=round(bm25[idx], 4),
                    vector_score=round(vector[idx], 4),
                    rrf_score=round(rrf[idx], 6),
                )
            )
        return results
