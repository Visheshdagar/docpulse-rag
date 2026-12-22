from docpulse.chunker import chunk_document
from docpulse.retrieval import HybridRetriever


def _build_retriever() -> HybridRetriever:
    chunks = []
    chunks.extend(
        chunk_document(
            "api",
            "API Guide",
            "## Idempotency\nUse the Idempotency-Key HTTP header to safely retry payment creation requests.",
        )
    )
    chunks.extend(
        chunk_document(
            "deploy",
            "Deploy Runbook",
            "## Rollback\nTrigger automatic canary rollback when HTTP 5xx error rates exceed one percent.",
        )
    )
    retriever = HybridRetriever(rrf_k=60)
    retriever.index(chunks)
    return retriever


def test_bm25_finds_exact_term() -> None:
    r = _build_retriever()
    hits = r.search("Idempotency-Key header retry", top_k=2, mode="bm25")
    assert hits[0].doc_id == "api"
    assert hits[0].bm25_score > 0


def test_vector_and_hybrid_match_expected_doc() -> None:
    r = _build_retriever()
    v_hits = r.search("canary rollback 5xx error", top_k=2, mode="vector")
    h_hits = r.search("canary rollback 5xx error", top_k=2, mode="hybrid")
    assert v_hits[0].doc_id == "deploy"
    assert h_hits[0].doc_id == "deploy"
    assert h_hits[0].rrf_score > 0
