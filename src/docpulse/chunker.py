"""Markdown heading-aware overlapping text chunker."""

from __future__ import annotations

import re

from .models import Chunk

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


def split_sections(markdown_text: str, default_section: str = "Overview") -> list[tuple[str, str]]:
    """Split markdown into (section_heading, body_text) pairs."""
    sections: list[tuple[str, list[str]]] = []
    current_heading = default_section
    current_lines: list[str] = []

    for line in markdown_text.splitlines():
        match = HEADING_RE.match(line)
        if match:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_heading, body))
            current_heading = match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    body = "\n".join(current_lines).strip()
    if body:
        sections.append((current_heading, body))
    return sections


def _clean_markdown(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"^\s*[-*]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_document(
    doc_id: str,
    title: str,
    content: str,
    tags: list[str] | None = None,
    chunk_size_words: int = 90,
    chunk_overlap_words: int = 20,
) -> list[Chunk]:
    """Chunk a markdown document preserving section headings and sliding overlap."""
    if chunk_size_words <= 0:
        raise ValueError("chunk_size_words must be positive")
    if chunk_overlap_words < 0 or chunk_overlap_words >= chunk_size_words:
        raise ValueError("chunk_overlap_words must be >= 0 and < chunk_size_words")

    step = chunk_size_words - chunk_overlap_words
    chunks: list[Chunk] = []
    chunk_idx = 0

    for section, raw_body in split_sections(content, default_section=title):
        cleaned = _clean_markdown(raw_body)
        words = cleaned.split()
        if not words:
            continue

        if len(words) <= chunk_size_words:
            chunk_idx += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::c{chunk_idx:03d}",
                    doc_id=doc_id,
                    doc_title=title,
                    section=section,
                    text=cleaned,
                    word_count=len(words),
                    tags=tags or [],
                )
            )
            continue

        start = 0
        while start < len(words):
            window = words[start : start + chunk_size_words]
            chunk_idx += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::c{chunk_idx:03d}",
                    doc_id=doc_id,
                    doc_title=title,
                    section=section,
                    text=" ".join(window),
                    word_count=len(window),
                    tags=tags or [],
                )
            )
            if start + chunk_size_words >= len(words):
                break
            start += step

    return chunks
