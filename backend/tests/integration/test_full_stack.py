"""
End-to-end test against a *live* stack: real Postgres, Redis, Qdrant, and a
real OpenAI API call. This is what you run locally or in CI after
`docker compose up -d` to prove the whole pipeline works together, not just
each unit in isolation.

Requires:
    RUN_INTEGRATION_TESTS=1
    API_BASE_URL (default http://localhost:8000)
    A valid OPENAI_API_KEY configured on the running `api`/`worker` services

Run with:
    RUN_INTEGRATION_TESTS=1 pytest tests/integration/test_full_stack.py -v

This suite is intentionally NOT run as part of the default `pytest` unit
test target (see README "Testing" section) because it needs the full Docker
Compose stack and a billable OpenAI key -- it is not something that should
run on every commit in an unrelated environment.
"""
import os
import time
import uuid

import httpx
import pytest

RUN = os.environ.get("RUN_INTEGRATION_TESTS") == "1"
BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "..", "fixtures")

pytestmark = pytest.mark.skipif(not RUN, reason="Set RUN_INTEGRATION_TESTS=1 with the stack running via docker compose")


@pytest.fixture(scope="module")
def client():
    with httpx.Client(base_url=f"{BASE_URL}/api/v1", timeout=60) as c:
        yield c


@pytest.fixture(scope="module")
def auth_headers(client):
    email = f"test-{uuid.uuid4().hex[:8]}@example.com"
    password = "SuperSecret123!"

    resp = client.post("/auth/register", json={"email": email, "password": password, "full_name": "Test User"})
    assert resp.status_code == 201, resp.text

    resp = client.post("/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health_ready_reports_all_dependencies_ok(client):
    resp = client.get("/health/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok", body


def test_full_ingestion_and_grounded_chat_flow(client, auth_headers):
    # 1. Upload a document
    with open(os.path.join(FIXTURES_DIR, "acme_employee_handbook.pdf"), "rb") as f:
        resp = client.post(
            "/documents/upload",
            headers=auth_headers,
            files={"file": ("acme_employee_handbook.pdf", f, "application/pdf")},
        )
    assert resp.status_code == 202, resp.text
    document_id = resp.json()["document_id"]

    # 2. Poll until the async Celery ingestion job completes
    for _ in range(30):
        resp = client.get(f"/documents/{document_id}", headers=auth_headers)
        status = resp.json()["status"]
        if status == "completed":
            break
        if status == "failed":
            pytest.fail(f"Ingestion failed: {resp.json()['error_message']}")
        time.sleep(2)
    else:
        pytest.fail("Ingestion did not complete within 60s")

    doc = resp.json()
    assert doc["chunk_count"] > 0
    assert doc["page_count"] == 3

    # 3. Ask a grounded question and verify citations point back to the doc
    resp = client.post(
        "/chat",
        headers=auth_headers,
        json={"message": "How many days of PTO do employees accrue per month?", "stream": False},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert "1.5" in body["answer"]
    assert len(body["citations"]) > 0
    assert body["citations"][0]["document_id"] == document_id
    assert "retrieval_ms" in body["latency_ms"]
    assert "rerank_ms" in body["latency_ms"]
    assert "llm_ms" in body["latency_ms"]


def test_metadata_filter_restricts_retrieval_to_named_document(client, auth_headers):
    with open(os.path.join(FIXTURES_DIR, "acme_q3_financials.xlsx"), "rb") as f:
        resp = client.post(
            "/documents/upload",
            headers=auth_headers,
            files={"file": ("acme_q3_financials.xlsx", f, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        )
    document_id = resp.json()["document_id"]

    for _ in range(30):
        resp = client.get(f"/documents/{document_id}", headers=auth_headers)
        if resp.json()["status"] in ("completed", "failed"):
            break
        time.sleep(2)

    resp = client.post(
        "/chat",
        headers=auth_headers,
        json={
            "message": "What was the marketing advertising spend in July?",
            "stream": False,
            "filters": {"document_ids": [document_id]},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    for citation in body["citations"]:
        assert citation["document_id"] == document_id
