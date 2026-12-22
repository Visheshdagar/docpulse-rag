from docpulse.engine import DocPulseEngine
from docpulse.evaluate import run_evaluation


def test_hybrid_benchmark_achieves_high_recall() -> None:
    engine = DocPulseEngine()
    report = run_evaluation(engine, mode="hybrid", top_k=3)
    assert report.total_queries == 12
    assert report.recall_at_k >= 0.9
    assert report.mrr >= 0.8
    assert report.avg_latency_ms >= 0
