import redis.asyncio as redis
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.session import get_db
from app.logging_conf import get_logger
from app.retrieval.vector_store import get_qdrant_client

router = APIRouter(tags=["health"])
settings = get_settings()
logger = get_logger("health_api")


@router.get("/health")
async def health() -> dict:
    """Liveness probe -- process is up. Does not check downstream dependencies."""
    return {"status": "ok"}


@router.get("/health/ready")
async def readiness(db: AsyncSession = Depends(get_db)) -> dict:
    """
    Readiness probe for Render and orchestration platforms.

    Returns HTTP 503 when any required dependency is unavailable so the
    platform does not route user traffic to a partially initialized instance.
    Error details are logged internally but not exposed to unauthenticated
    callers.
    """
    checks: dict[str, str] = {}

    try:
        await db.execute(text("SELECT 1"))
        checks["postgres"] = "ok"
    except Exception as exc:
        logger.error("readiness_dependency_failed", dependency="postgres", error=str(exc))
        checks["postgres"] = "error"

    if settings.REDIS_ENABLED:
        redis_client = redis.from_url(settings.REDIS_URL)
        try:
            await redis_client.ping()
            checks["redis"] = "ok"
        except Exception as exc:
            logger.error("readiness_dependency_failed", dependency="redis", error=str(exc))
            checks["redis"] = "error"
        finally:
            await redis_client.aclose()

    try:
        await get_qdrant_client().get_collections()
        checks["qdrant"] = "ok"
    except Exception as exc:
        logger.error("readiness_dependency_failed", dependency="qdrant", error=str(exc))
        checks["qdrant"] = "error"

    if all(value == "ok" for value in checks.values()):
        return {"status": "ok", "checks": checks}

    raise HTTPException(
        status_code=503,
        detail={"status": "degraded", "checks": checks},
    )
