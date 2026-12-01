import time
import uuid

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator

from app.api.routes_auth import router as auth_router
from app.api.routes_chat import router as chat_router
from app.api.routes_documents import router as documents_router
from app.api.routes_health import router as health_router
from app.config import get_settings
from app.ingestion.parsers.base import ParsingError
from app.logging_conf import configure_logging, get_logger
from app.retrieval.vector_store import close_qdrant_client, ensure_collection
from app.chat.memory import close_redis_client
from app.db.session import engine
from app.storage.documents import close_storage_client

settings = get_settings()
configure_logging()
logger = get_logger("main")

app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "Enterprise RAG platform: multi-format document ingestion, hybrid "
        "(vector + keyword) retrieval with cross-encoder reranking, grounded "
        "streaming chat with inline citations, and persistent Redis-backed "
        "conversation memory."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    """Binds a request_id + timing to every log line emitted while handling
    this request, and adds `X-Request-ID` / `X-Process-Time` response headers
    -- this is the mechanism behind the per-request latency numbers described
    in the README's observability section."""
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id, path=request.url.path, method=request.method)

    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("unhandled_exception")
        raise
    duration_ms = (time.perf_counter() - start) * 1000

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{duration_ms:.1f}"
    logger.info("request_completed", status_code=response.status_code, duration_ms=round(duration_ms, 1))
    return response


@app.exception_handler(ParsingError)
async def parsing_error_handler(request: Request, exc: ParsingError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.on_event("startup")
async def on_startup() -> None:
    logger.info("app_starting", env=settings.ENV)
    await ensure_collection()
    logger.info("app_ready")


@app.on_event("shutdown")
async def on_shutdown() -> None:
    """Close process-wide clients and connection pools during Render shutdown."""
    await close_redis_client()
    await close_qdrant_client()
    await close_storage_client()
    await engine.dispose()
    logger.info("app_shutdown_complete")


Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)

app.include_router(health_router, prefix=settings.API_V1_PREFIX)
app.include_router(auth_router, prefix=settings.API_V1_PREFIX)
app.include_router(documents_router, prefix=settings.API_V1_PREFIX)
app.include_router(chat_router, prefix=settings.API_V1_PREFIX)


@app.get("/", include_in_schema=False)
async def root() -> dict:
    return {"name": settings.APP_NAME, "docs": "/docs", "health": f"{settings.API_V1_PREFIX}/health"}
