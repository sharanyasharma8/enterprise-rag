"""
These tests don't require Postgres/Redis/Qdrant to be running -- they only
verify that the FastAPI app assembles correctly (all routers wire up, the
OpenAPI schema generates without error) and that the dependency-free
liveness endpoint responds. Anything touching a real database session is
covered by tests/integration/test_full_stack.py, which is gated behind
RUN_INTEGRATION_TESTS=1 and requires `docker compose up`.
"""
from fastapi.testclient import TestClient


def test_app_imports_and_all_routers_are_registered():
    from app.main import app

    paths = {r.path for r in app.routes if hasattr(r, "path")}
    expected = {
        "/api/v1/health",
        "/api/v1/health/ready",
        "/api/v1/auth/register",
        "/api/v1/auth/login",
        "/api/v1/auth/me",
        "/api/v1/documents/upload",
        "/api/v1/documents",
        "/api/v1/chat/sessions",
        "/api/v1/chat",
        "/api/v1/chat/stream",
    }
    assert expected.issubset(paths)


def test_liveness_endpoint_requires_no_dependencies():
    from app.main import app

    client = TestClient(app)
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_openapi_schema_generates_without_error():
    from app.main import app

    client = TestClient(app)
    response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "Enterprise AI Knowledge Assistant"
    assert "/api/v1/chat" in schema["paths"]


def test_unauthenticated_document_upload_is_rejected():
    from app.main import app

    client = TestClient(app)
    response = client.post("/api/v1/documents/upload", files={"file": ("test.pdf", b"%PDF-1.4", "application/pdf")})

    assert response.status_code == 401
