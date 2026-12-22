"""Grounded answer generation with inline citations and optional LLM providers."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from .models import Citation, RetrievedChunk
from .retrieval import tokenize

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    citations: list[Citation] = []
    for idx, chunk in enumerate(chunks, start=1):
        excerpt = chunk.text[:220].rstrip()
        if len(chunk.text) > 220:
            excerpt += "..."
        citations.append(
            Citation(
                marker=f"[S{idx}]",
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                doc_title=chunk.doc_title,
                section=chunk.section,
                excerpt=excerpt,
                score=chunk.score,
            )
        )
    return citations


def _extractive_synthesize(question: str, chunks: list[RetrievedChunk]) -> str:
    q_tokens = set(tokenize(question))
    scored_sentences: list[tuple[float, str, int]] = []

    for idx, chunk in enumerate(chunks, start=1):
        sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(chunk.text) if len(s.strip()) >= 20]
        if not sentences:
            sentences = [chunk.text.strip()]
        for sentence in sentences:
            s_tokens = tokenize(sentence)
            if not s_tokens:
                continue
            overlap = len(q_tokens.intersection(s_tokens))
            if overlap == 0 and idx > 1:
                continue
            density = overlap / max(1.0, len(q_tokens) ** 0.5)
            rank_bonus = 1.0 / (idx + 0.5)
            scored_sentences.append((density + rank_bonus + chunk.vector_score, sentence, idx))

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    selected: list[str] = []
    seen: set[str] = set()
    for _, sentence, idx in scored_sentences:
        norm = sentence.lower()
        if norm in seen:
            continue
        seen.add(norm)
        selected.append(f"{sentence} [S{idx}]")
        if len(selected) >= 3:
            break

    if not selected and chunks:
        return f"{chunks[0].text[:320].rstrip()} [S1]"
    return " ".join(selected)


def _call_openai(question: str, chunks: list[RetrievedChunk], api_key: str, model: str) -> str:
    context = "\n\n".join(
        f"[S{i}] {c.doc_title} — {c.section}\n{c.text}" for i, c in enumerate(chunks, start=1)
    )
    payload = {
        "model": model or "gpt-4o-mini",
        "temperature": 0.1,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer the user question using ONLY the provided context snippets. "
                    "Cite supporting facts inline with [S1], [S2], etc. If context is insufficient, say so."
                ),
            },
            {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}"},
        ],
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()


def _call_gemini(question: str, chunks: list[RetrievedChunk], api_key: str, model: str) -> str:
    context = "\n\n".join(
        f"[S{i}] {c.doc_title} — {c.section}\n{c.text}" for i, c in enumerate(chunks, start=1)
    )
    target_model = model or "gemini-2.0-flash"
    prompt = (
        "Answer the user question using ONLY the provided context snippets. "
        "Cite supporting facts inline with [S1], [S2], etc. If context is insufficient, say so.\n\n"
        f"Question: {question}\n\nContext:\n{context}"
    )
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent?key={api_key}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    min_confidence: float = 0.08,
    provider: str = "extractive",
    openai_api_key: str = "",
    gemini_api_key: str = "",
    model: str = "",
) -> tuple[str, list[Citation], float, bool, str]:
    """Return (answer, citations, confidence, abstained, used_provider)."""
    if not chunks:
        return (
            "I could not find relevant documentation in the knowledge base to answer this question.",
            [],
            0.0,
            True,
            "extractive",
        )

    confidence = round(min(1.0, max(c.vector_score for c in chunks) * 1.35 + (0.15 if chunks[0].bm25_score > 1.0 else 0.0)), 3)
    if chunks[0].bm25_score <= 0.0 and chunks[0].vector_score < min_confidence:
        return (
            "I do not have enough grounded evidence in the indexed documents to answer confidently. "
            "Try rephrasing with domain terms or ingesting the relevant document.",
            [],
            confidence,
            True,
            "extractive",
        )

    citations = _build_citations(chunks)
    if provider == "openai" and (openai_api_key or os.getenv("OPENAI_API_KEY")):
        try:
            ans = _call_openai(question, chunks, openai_api_key or os.environ["OPENAI_API_KEY"], model)
            return ans, citations, confidence, False, "openai"
        except (urllib.error.URLError, KeyError, TimeoutError):
            pass

    if provider == "gemini" and (gemini_api_key or os.getenv("GEMINI_API_KEY")):
        try:
            ans = _call_gemini(question, chunks, gemini_api_key or os.environ["GEMINI_API_KEY"], model)
            return ans, citations, confidence, False, "gemini"
        except (urllib.error.URLError, KeyError, TimeoutError):
            pass

    answer = _extractive_synthesize(question, chunks)
    return answer, citations, confidence, False, "extractive"
