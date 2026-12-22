"""Automated RAG evaluation harness (Recall@1, Recall@K, MRR, keyword coverage)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Settings
from .engine import DocPulseEngine
from .models import EvalItemResult, EvalReport, RetrievalMode


def run_evaluation(
    engine: DocPulseEngine,
    benchmark_path: Path | None = None,
    mode: RetrievalMode = "hybrid",
    top_k: int = 3,
) -> EvalReport:
    path = benchmark_path or engine.settings.benchmark_path
    cases = json.loads(path.read_text(encoding="utf-8"))

    items: list[EvalItemResult] = []
    for case in cases:
        response = engine.query(case["question"], top_k=top_k, mode=mode)
        predicted_doc_ids = [c.doc_id for c in response.retrieved_chunks]
        expected = case["expected_doc_id"]

        hit_at_1 = bool(predicted_doc_ids and predicted_doc_ids[0] == expected)
        hit_at_k = expected in predicted_doc_ids
        rr = 0.0
        for rank, doc_id in enumerate(predicted_doc_ids, start=1):
            if doc_id == expected:
                rr = 1.0 / rank
                break

        expected_keywords = [k.lower() for k in case.get("expected_keywords", [])]
        combined_context = " ".join(c.text.lower() for c in response.retrieved_chunks)
        if expected_keywords:
            hits = sum(1 for kw in expected_keywords if kw in combined_context)
            coverage = hits / len(expected_keywords)
        else:
            coverage = 1.0

        items.append(
            EvalItemResult(
                question=case["question"],
                expected_doc_id=expected,
                predicted_doc_ids=predicted_doc_ids,
                hit_at_1=hit_at_1,
                hit_at_k=hit_at_k,
                reciprocal_rank=round(rr, 4),
                keyword_coverage=round(coverage, 4),
                latency_ms=response.latency_ms,
            )
        )

    total = len(items) or 1
    return EvalReport(
        mode=mode,
        top_k=top_k,
        total_queries=len(items),
        recall_at_1=round(sum(1 for i in items if i.hit_at_1) / total, 4),
        recall_at_k=round(sum(1 for i in items if i.hit_at_k) / total, 4),
        mrr=round(sum(i.reciprocal_rank for i in items) / total, 4),
        avg_keyword_coverage=round(sum(i.keyword_coverage for i in items) / total, 4),
        avg_latency_ms=round(sum(i.latency_ms for i in items) / total, 3),
        items=items,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DocPulse RAG retrieval quality.")
    parser.add_argument("--mode", choices=["bm25", "vector", "hybrid", "all"], default="all")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    engine = DocPulseEngine(Settings())
    modes: list[RetrievalMode] = ["bm25", "vector", "hybrid"] if args.mode == "all" else [args.mode]
    print(f"{'Mode':<8} {'R@1':>8} {'R@K':>8} {'MRR':>8} {'KW Cov':>8} {'Latency':>10}")
    print("-" * 56)
    for m in modes:
        report = run_evaluation(engine, mode=m, top_k=args.top_k)
        print(
            f"{report.mode:<8} {report.recall_at_1:>8.2%} {report.recall_at_k:>8.2%} "
            f"{report.mrr:>8.4f} {report.avg_keyword_coverage:>8.2%} {report.avg_latency_ms:>8.3f}ms"
        )


if __name__ == "__main__":
    main()
