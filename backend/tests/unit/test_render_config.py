from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from app.config import Settings


def test_render_connection_strings_are_converted_to_async_and_sync_urls():
    settings = Settings(
        _env_file=None,
        RENDER_DATABASE_URL="postgresql://rag:secret@db.internal:5432/rag",
        RENDER_REDIS_URL="redis://red.internal:6379",
    )

    assert settings.DATABASE_URL.startswith("postgresql+asyncpg://")
    assert settings.SYNC_DATABASE_URL.startswith("postgresql+psycopg2://")
    assert settings.REDIS_URL == "redis://red.internal:6379/0"
    assert settings.CELERY_BROKER_URL == "redis://red.internal:6379/1"
    assert settings.CELERY_RESULT_BACKEND == "redis://red.internal:6379/2"


def test_production_requires_shared_storage_and_managed_qdrant_credentials():
    with pytest.raises(ValidationError, match="QDRANT_URL and QDRANT_API_KEY"):
        Settings(
            _env_file=None,
            ENV="production",
            DEBUG=False,
            JWT_SECRET_KEY="s" * 64,
            OPENAI_API_KEY="test-openai-key",
            RENDER_DATABASE_URL="postgresql://rag:long-password@db.internal:5432/rag",
            STORAGE_BACKEND="s3",
            S3_BUCKET="rag-private",
            S3_ENDPOINT_URL="https://account.r2.cloudflarestorage.com",
            S3_ACCESS_KEY_ID="access",
            S3_SECRET_ACCESS_KEY="secret",
        )


def test_production_rejects_local_cors_origin():
    with pytest.raises(ValidationError, match="local origins"):
        Settings(
            _env_file=None,
            ENV="production",
            DEBUG=False,
            JWT_SECRET_KEY="s" * 64,
            OPENAI_API_KEY="test-openai-key",
            QDRANT_URL="https://cluster.qdrant.io",
            QDRANT_API_KEY="qdrant-key",
            RENDER_DATABASE_URL="postgresql://rag:long-password@db.internal:5432/rag",
            STORAGE_BACKEND="s3",
            S3_BUCKET="rag-private",
            CORS_ALLOWED_ORIGINS=["http://localhost:3000"],
        )


def test_free_render_demo_uses_inline_ingestion_without_redis_or_s3():
    settings = Settings(
        _env_file=None,
        ENV="demo",
        DEBUG=False,
        JWT_SECRET_KEY="d" * 64,
        OPENAI_API_KEY="test-openai-key",
        QDRANT_URL="https://cluster.qdrant.io",
        QDRANT_API_KEY="qdrant-key",
        RENDER_DATABASE_URL="postgresql://rag:secret@db.internal:5432/rag",
        REDIS_ENABLED=False,
        INGESTION_MODE="inline",
        STORAGE_BACKEND="local",
    )

    assert settings.INGESTION_MODE == "inline"
    assert settings.REDIS_ENABLED is False
    assert settings.STORAGE_BACKEND == "local"


def test_render_blueprint_has_only_free_resources_and_uses_lightweight_demo_image():
    repository_root = Path(__file__).resolve().parents[3]
    blueprint = yaml.safe_load(
        (repository_root / "render.yaml").read_text(encoding="utf-8")
    )

    services = blueprint["services"]
    databases = blueprint["databases"]

    assert len(services) == 1
    assert services[0]["type"] == "web"
    assert services[0]["plan"] == "free"
    assert services[0]["dockerfilePath"] == "./Dockerfile.demo"
    assert len(databases) == 1
    assert databases[0]["plan"] == "free"

    demo_requirements = (
        repository_root / "backend" / "requirements-demo.txt"
    ).read_text(encoding="utf-8")
    assert "sentence-transformers" not in demo_requirements
    assert "torch==" not in demo_requirements
    assert "celery==" not in demo_requirements
    assert "flower==" not in demo_requirements
