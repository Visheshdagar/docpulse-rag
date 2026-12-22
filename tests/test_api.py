from fastapi.testclient import TestClient

from docpulse.api import app

client = TestClient(app)


def test_health_and_stats() -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["documents"] >= 6

    stats = client.get("/stats")
    assert stats.status_code == 200
    assert stats.json()["chunk_count"] >= 6


def test_query_returns_grounded_citations() -> None:
    resp = client.post(
        "/query",
        json={"question": "How long do we retain audit logs?", "top_k": 3, "mode": "hybrid"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is False
    assert "[S1]" in data["answer"]
    assert data["citations"][0]["doc_id"] == "data_privacy_policy"


def test_abstains_on_unrelated_query() -> None:
    resp = client.post(
        "/query",
        json={"question": "quantum banana telescope zeppelin", "top_k": 3, "mode": "hybrid"},
    )
    assert resp.status_code == 200
    assert resp.json()["abstained"] is True


def test_ingest_and_delete_lifecycle() -> None:
    payload = {
        "doc_id": "temp_test_policy",
        "title": "Temporary Test Policy",
        "content": "## Widget Quota\nEach developer sandbox receives 500 synthetic widgets per hour.",
        "tags": ["test"],
    }
    created = client.post("/ingest", json=payload)
    assert created.status_code == 201
    assert created.json()["chunks_indexed"] == 1

    query = client.post(
        "/query",
        json={"question": "How many synthetic widgets per hour?", "top_k": 2, "mode": "hybrid"},
    )
    assert query.status_code == 200
    assert query.json()["citations"][0]["doc_id"] == "temp_test_policy"

    deleted = client.delete("/documents/temp_test_policy")
    assert deleted.status_code == 200

    missing = client.delete("/documents/temp_test_policy")
    assert missing.status_code == 404
