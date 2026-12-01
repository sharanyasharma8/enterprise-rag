"""
Centralized application settings with local Compose and managed-service support.
"""

from functools import lru_cache
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Enterprise AI Knowledge Assistant"
    ENV: Literal["local", "test", "staging", "demo", "production"] = "local"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"

    JWT_SECRET_KEY: str = Field(default="CHANGE_ME_IN_PRODUCTION")
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=60, ge=1)
    REFRESH_TOKEN_EXPIRE_MINUTES: int = Field(default=60 * 24 * 7, ge=1)

    # Render supplies a managed Postgres connection string. Local Compose
    # continues to use the discrete POSTGRES_* fields below.
    RENDER_DATABASE_URL: str | None = None
    POSTGRES_HOST: str = "postgres"
    POSTGRES_PORT: int = Field(default=5432, ge=1, le=65535)
    POSTGRES_USER: str = "rag_user"
    POSTGRES_PASSWORD: str = "rag_password"
    POSTGRES_DB: str = "rag_db"

    @property
    def DATABASE_URL(self) -> str:
        if self.RENDER_DATABASE_URL:
            return make_url(self.RENDER_DATABASE_URL).set(
                drivername="postgresql+asyncpg"
            ).render_as_string(hide_password=False)
        return URL.create(
            "postgresql+asyncpg",
            username=self.POSTGRES_USER,
            password=self.POSTGRES_PASSWORD,
            host=self.POSTGRES_HOST,
            port=self.POSTGRES_PORT,
            database=self.POSTGRES_DB,
        ).render_as_string(hide_password=False)

    @property
    def SYNC_DATABASE_URL(self) -> str:
        """Synchronous URL used by Alembic migrations."""
        if self.RENDER_DATABASE_URL:
            return make_url(self.RENDER_DATABASE_URL).set(
                drivername="postgresql+psycopg2"
            ).render_as_string(hide_password=False)
        return URL.create(
            "postgresql+psycopg2",
            username=self.POSTGRES_USER,
            password=self.POSTGRES_PASSWORD,
            host=self.POSTGRES_HOST,
            port=self.POSTGRES_PORT,
            database=self.POSTGRES_DB,
        ).render_as_string(hide_password=False)

    # Redis is optional. Free Render demo mode reads chat history directly from Postgres.
    REDIS_ENABLED: bool = True
    # Render Key Value exposes a single Redis-compatible connection string.
    # Local Compose uses three logical Redis databases.
    RENDER_REDIS_URL: str | None = None
    REDIS_HOST: str = "redis"
    REDIS_PORT: int = Field(default=6379, ge=1, le=65535)
    REDIS_DB: int = Field(default=0, ge=0)
    CELERY_BROKER_DB: int = Field(default=1, ge=0)
    CELERY_RESULT_DB: int = Field(default=2, ge=0)

    def _redis_url_for_db(self, database: int) -> str:
        if not self.RENDER_REDIS_URL:
            return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{database}"
        parsed = urlsplit(self.RENDER_REDIS_URL)
        return urlunsplit(
            (parsed.scheme, parsed.netloc, f"/{database}", parsed.query, parsed.fragment)
        )

    @property
    def REDIS_URL(self) -> str:
        return self._redis_url_for_db(self.REDIS_DB)

    @property
    def CELERY_BROKER_URL(self) -> str:
        return self._redis_url_for_db(self.CELERY_BROKER_DB)

    @property
    def CELERY_RESULT_BACKEND(self) -> str:
        return self._redis_url_for_db(self.CELERY_RESULT_DB)

    # Free demo ingestion runs in the API process; Compose/production use Celery.
    INGESTION_MODE: Literal["celery", "inline"] = "celery"

    QDRANT_URL: str | None = None
    QDRANT_API_KEY: str | None = None
    QDRANT_HOST: str = "qdrant"
    QDRANT_PORT: int = Field(default=6333, ge=1, le=65535)
    QDRANT_COLLECTION: str = "knowledge_base"
    QDRANT_VECTOR_SIZE: int = Field(default=1536, ge=1)

    OPENAI_API_KEY: str = Field(default="")
    OPENAI_CHAT_MODEL: str = "gpt-4o-mini"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    OPENAI_TEMPERATURE: float = Field(default=0.1, ge=0, le=2)
    OPENAI_EMBEDDING_PRICE_PER_1M_USD: float | None = Field(default=None, ge=0)
    OPENAI_INPUT_PRICE_PER_1M_USD: float | None = Field(default=None, ge=0)
    OPENAI_OUTPUT_PRICE_PER_1M_USD: float | None = Field(default=None, ge=0)

    RETRIEVAL_TOP_K: int = Field(default=25, ge=1)
    RERANK_TOP_K: int = Field(default=5, ge=1)
    HYBRID_ALPHA: float = Field(default=0.5, ge=0, le=1)
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANKER_ENABLED: bool = True

    CHUNK_SIZE_TOKENS: int = Field(default=400, ge=1)
    CHUNK_OVERLAP_TOKENS: int = Field(default=60, ge=0)

    MEMORY_TTL_SECONDS: int = Field(default=60 * 60 * 24 * 7, ge=1)
    MEMORY_MAX_TURNS: int = Field(default=20, ge=1)

    MAX_UPLOAD_MB: int = Field(default=50, ge=1)
    UPLOAD_DIR: str = "/data/uploads"
    STORAGE_BACKEND: Literal["local", "s3"] = "local"
    S3_BUCKET: str | None = None
    S3_REGION: str = "auto"
    S3_ENDPOINT_URL: str | None = None
    S3_ACCESS_KEY_ID: str | None = None
    S3_SECRET_ACCESS_KEY: str | None = None
    ALLOWED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".pptx", ".xlsx")

    CORS_ALLOWED_ORIGINS: list[str] = Field(default_factory=list)

    LOG_LEVEL: str = "INFO"
    LOG_JSON: bool = True

    @model_validator(mode="after")
    def validate_runtime_security(self) -> "Settings":
        if self.CHUNK_OVERLAP_TOKENS >= self.CHUNK_SIZE_TOKENS:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS.")

        if self.STORAGE_BACKEND == "s3":
            if not self.S3_BUCKET:
                raise ValueError("S3_BUCKET is required when STORAGE_BACKEND=s3.")
            if self.S3_ENDPOINT_URL and not (
                self.S3_ACCESS_KEY_ID and self.S3_SECRET_ACCESS_KEY
            ):
                raise ValueError("S3-compatible endpoints require access and secret keys.")

        if self.ENV in {"production", "demo"}:
            mode_name = "Production/demo"
            if len(self.JWT_SECRET_KEY.encode("utf-8")) < 32:
                raise ValueError(f"{mode_name} JWT_SECRET_KEY must contain at least 32 bytes.")
            if self.JWT_SECRET_KEY == "CHANGE_ME_IN_PRODUCTION":
                raise ValueError(f"{mode_name} JWT_SECRET_KEY must not use the example value.")
            if self.DEBUG:
                raise ValueError(f"DEBUG must be false in {self.ENV}.")
            if self.ENV == "production" and self.POSTGRES_PASSWORD == "rag_password" and not self.RENDER_DATABASE_URL:
                raise ValueError("Production POSTGRES_PASSWORD must not use the example value.")
            if not self.OPENAI_API_KEY:
                raise ValueError(f"OPENAI_API_KEY must be set in {self.ENV}.")
            if not self.QDRANT_URL or not self.QDRANT_API_KEY:
                raise ValueError(f"QDRANT_URL and QDRANT_API_KEY are required in {self.ENV}.")
            if self.ENV == "production" and self.STORAGE_BACKEND != "s3":
                raise ValueError("Production deployments must use shared S3-compatible document storage.")
            if self.ENV == "demo":
                if self.INGESTION_MODE != "inline":
                    raise ValueError("Demo deployments must use INGESTION_MODE=inline.")
                if self.REDIS_ENABLED:
                    raise ValueError("Demo deployments must disable Redis with REDIS_ENABLED=false.")
                if self.STORAGE_BACKEND != "local":
                    raise ValueError("Demo deployments use ephemeral local storage, not S3.")
            local_origins = ("http://localhost", "http://127.0.0.1")
            has_local_origin = any(
                origin.startswith(local_origins) for origin in self.CORS_ALLOWED_ORIGINS
            )
            if "*" in self.CORS_ALLOWED_ORIGINS or has_local_origin:
                raise ValueError("Production CORS_ALLOWED_ORIGINS cannot include wildcard or local origins.")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
