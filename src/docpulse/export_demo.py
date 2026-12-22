"""Export indexed chunks and live evaluation benchmarks for the GitHub Pages demo."""

from __future__ import annotations

import json
from pathlib import Path

from .config import BASE_DIR, Settings
from .engine import DocPulseEngine
from .evaluate import run_evaluation
from .models import RetrievalMode


def export_demo_bundle(output_path: Path | None = None) -> Path:
    engine = DocPulseEngine(Settings())
    target = output_path or (BASE_DIR / "docs" / "data" / "demo_bundle.json")
    target.parent.mkdir(parents=True, exist_ok=True)

    modes: list[RetrievalMode] = ["bm25", "vector", "hybrid"]
    benchmarks = []
    for mode in modes:
        report = run_evaluation(engine, mode=mode, top_k=3)
        benchmarks.append(
            {
                "mode": report.mode,
                "recall_at_1": report.recall_at_1,
                "recall_at_k": report.recall_at_k,
                "mrr": report.mrr,
                "avg_keyword_coverage": report.avg_keyword_coverage,
                "avg_latency_ms": report.avg_latency_ms,
                "total_queries": report.total_queries,
            }
        )

    qa_cases = json.loads(engine.settings.benchmark_path.read_text(encoding="utf-8"))
    bundle = {
        "stats": engine.stats(),
        "documents": engine.list_documents(),
        "chunks": [c.model_dump() for c in engine._chunks],
        "benchmarks": benchmarks,
        "sample_questions": [case["question"] for case in qa_cases[:6]],
    }
    target.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return target


if __name__ == "__main__":
    path = export_demo_bundle()
    print(f"Exported demo bundle to {path}")
