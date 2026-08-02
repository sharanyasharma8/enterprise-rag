import asyncio
import uuid

from app.ingestion.celery_app import celery_app
from app.ingestion.pipeline import process_document


@celery_app.task(name="ingest_document", bind=True, max_retries=2, default_retry_delay=10)
def ingest_document_task(self, document_id: str) -> str:
    """
    Celery entrypoint. Celery tasks are synchronous by contract, so we bridge
    into our async pipeline with asyncio.run() -- each task run gets its own
    fresh event loop, which is the simplest correct way to call async code
    from a sync Celery worker without leaking loops across tasks.
    """
    try:
        asyncio.run(process_document(uuid.UUID(document_id)))
    except Exception as exc:  # pragma: no cover - retry path
        raise self.retry(exc=exc) from exc
    return document_id
