"""Environment-driven configuration for DocPulse RAG."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    docs_dir: Path = Path(os.getenv("DOCPULSE_DOCS_DIR", str(BASE_DIR / "data" / "docs")))
    benchmark_path: Path = Path(os.getenv("DOCPULSE_BENCHMARK_PATH", str(BASE_DIR / "eval" / "qa_benchmark.json")))
    chunk_size_words: int = int(os.getenv("DOCPULSE_CHUNK_SIZE", "90"))
    chunk_overlap_words: int = int(os.getenv("DOCPULSE_CHUNK_OVERLAP", "20"))
    rrf_k: int = int(os.getenv("DOCPULSE_RRF_K", "60"))
    min_confidence: float = float(os.getenv("DOCPULSE_MIN_CONFIDENCE", "0.08"))
    llm_provider: str = os.getenv("DOCPULSE_LLM_PROVIDER", "extractive").lower()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    llm_model: str = os.getenv("DOCPULSE_LLM_MODEL", "")
