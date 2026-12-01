"""
Centralized, environment-driven application configuration.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Enterprise AI Knowledge Assistant"
    ENV: Literal["local", "test", "staging", "production"] = "local"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"

    JWT_SECRET_KEY: str = Field(default="CHANGE_ME_IN_PRODUCTION")
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=60, ge=1)
    REFRESH_TOKEN_EXPIRE_MINUTES: int = Field(default=60 * 24 * 7, ge=1)

    POSTGRES_HOST: str = "postgres"
    POSTGRES_PORT: int = Field(default=5432, ge=1, le=65535)
    POSTGRES_USER: str = "rag_user"
    POSTGRES_PASSWORD: str = "rag_password"
    POSTGRES_DB: str = "rag_db"

    @property
    def DATABASE_URL(self) -> str:
        return (
            f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    @property
    def SYNC_DATABASE_URL(self) -> str:
        """Used by synchronous Alembic migrations."""
        return (
            f"postgresql+psycopg2://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    REDIS_HOST: str = "redis"
    REDIS_PORT: int = Field(default=6379, ge=1, le=65535)
    REDIS_DB: int = Field(default=0, ge=0)

    @property
    def REDIS_URL(self) -> str:
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"

    CELERY_BROKER_DB: int = Field(default=1, ge=0)
    CELERY_RESULT_DB: int = Field(default=2, ge=0)

    @property
    def CELERY_BROKER_URL(self) -> str:
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.CELERY_BROKER_DB}"

    @property
    def CELERY_RESULT_BACKEND(self) -> str:
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.CELERY_RESULT_DB}"

    QDRANT_HOST: str = "qdrant"
    QDRANT_PORT: int = Field(default=6333, ge=1, le=65535)
    QDRANT_COLLECTION: str = "knowledge_base"
    QDRANT_VECTOR_SIZE: int = Field(default=1536, ge=1)

    OPENAI_API_KEY: str = Field(default="")
    OPENAI_CHAT_MODEL: str = "gpt-4o-mini"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    OPENAI_TEMPERATURE: float = Field(default=0.1, ge=0, le=2)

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
    ALLOWED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".pptx", ".xlsx")

    CORS_ALLOWED_ORIGINS: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000"]
    )

    LOG_LEVEL: str = "INFO"
    LOG_JSON: bool = True

    @model_validator(mode="after")
    def validate_runtime_security(self) -> "Settings":
        if self.CHUNK_OVERLAP_TOKENS >= self.CHUNK_SIZE_TOKENS:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS.")

        if self.ENV == "production":
            if len(self.JWT_SECRET_KEY.encode("utf-8")) < 32:
                raise ValueError("Production JWT_SECRET_KEY must contain at least 32 bytes.")
            if self.JWT_SECRET_KEY == "CHANGE_ME_IN_PRODUCTION":
                raise ValueError("Production JWT_SECRET_KEY must not use the example value.")
            if self.DEBUG:
                raise ValueError("DEBUG must be false in production.")
            if self.POSTGRES_PASSWORD == "rag_password":
                raise ValueError("Production POSTGRES_PASSWORD must not use the example value.")
            if not self.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY must be set in production.")
            local_origins = ("http://localhost", "http://127.0.0.1")
            has_local_origin = any(
                origin.startswith(local_origins) for origin in self.CORS_ALLOWED_ORIGINS
            )
            if not self.CORS_ALLOWED_ORIGINS or "*" in self.CORS_ALLOWED_ORIGINS or has_local_origin:
                raise ValueError("Production CORS_ALLOWED_ORIGINS must be an explicit non-local allowlist.")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
