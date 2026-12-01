import asyncio
import uuid

from celery.signals import worker_process_shutdown

from app.db.session import engine
from app.ingestion.celery_app import celery_app
from app.ingestion.pipeline import process_document
from app.retrieval.embeddings import close_embedding_client
from app.retrieval.vector_store import close_qdrant_client
from app.storage.documents import close_storage_client

_worker_loop: asyncio.AbstractEventLoop | None = None


def _get_worker_loop() -> asyncio.AbstractEventLoop:
    """Reuse one event loop per Celery worker process for pooled async clients."""
    global _worker_loop
    if _worker_loop is None or _worker_loop.is_closed():
        _worker_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(_worker_loop)
    return _worker_loop


@celery_app.task(name="ingest_document", bind=True, max_retries=2, default_retry_delay=10)
def ingest_document_task(self, document_id: str) -> str:
    """
    Celery tasks are synchronous, so run the async ingestion pipeline on a
    persistent process-local event loop. The SQLAlchemy async engine and
    OpenAI async client are process-wide and must not cross event loops.
    """
    try:
        _get_worker_loop().run_until_complete(process_document(uuid.UUID(document_id)))
    except Exception as exc:  # pragma: no cover - retry path
        raise self.retry(exc=exc) from exc
    return document_id


@worker_process_shutdown.connect
def _close_worker_resources(**_kwargs) -> None:
    """Close async clients and the event loop when a prefork worker exits."""
    global _worker_loop
    if _worker_loop is None or _worker_loop.is_closed():
        return

    async def close_resources() -> None:
        await close_embedding_client()
        await close_qdrant_client()
        await close_storage_client()
        await engine.dispose()
        await _worker_loop.shutdown_asyncgens()

    _worker_loop.run_until_complete(close_resources())
    _worker_loop.close()
    asyncio.set_event_loop(None)
    _worker_loop = None
