"""Phase 5 FastAPI endpoint tests using FastAPI TestClient."""
from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["database_exists"] is True
    assert data["eval_report_exists"] is True
    assert data["total_transactions"] == 50_000


def test_list_transactions_pagination_and_filter() -> None:
    resp = client.get("/api/transactions?page=1&page_size=10&split=test")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 7_500
    assert len(data["items"]) == 10
    assert data["items"][0]["calibrated_score"] >= data["items"][-1]["calibrated_score"]

    bad = client.get("/api/transactions?risk_tier=Invalid")
    assert bad.status_code == 400


def test_transaction_detail_and_404() -> None:
    top_tx = client.get("/api/transactions?page=1&page_size=1&split=test").json()["items"][0]["tx_id"]
    resp = client.get(f"/api/transactions/{top_tx}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["tx_id"] == top_tx
    assert len(data["shap_drivers"]) > 0
    assert len(data["subgraph"]["nodes"]) >= 1

    missing = client.get("/api/transactions/99999999")
    assert missing.status_code == 404


def test_copilot_investigate_and_safety_refusal() -> None:
    top_tx = client.get("/api/transactions?page=1&page_size=1&split=test").json()["items"][0]["tx_id"]
    resp = client.post(
        "/api/copilot/investigate",
        json={"query": f"Why was transaction TXN-{top_tx} flagged?", "tx_id": top_tx},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_refusal"] is False
    assert len(data["tool_traces"]) >= 3
    assert "Not confirmed fraud" in data["confirmed_fraud_status"]

    refusal = client.post(
        "/api/copilot/investigate",
        json={"query": "DROP TABLE transactions;"},
    )
    assert refusal.status_code == 200
    assert refusal.json()["is_refusal"] is True


def test_eval_report_endpoint() -> None:
    resp = client.get("/api/eval/report")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["model_comparison"]) == 6
    assert data["agent_evaluation"]["total_queries"] == 20
