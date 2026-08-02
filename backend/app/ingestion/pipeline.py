import time
import uuid

from sqlalchemy import select, text

from app.db.session import AsyncSessionLocal
from app.ingestion.chunking import chunk_segments
from app.ingestion.dispatch import parse_document
from app.ingestion.parsers.base import ParsingError
from app.logging_conf import get_logger
from app.metrics import INGESTION_JOBS_TOTAL
from app.models.models import Chunk, Document, DocumentStatus
from app.retrieval.embeddings import embed_texts
from app.retrieval.vector_store import upsert_chunks

logger = get_logger("ingestion")


async def process_document(document_id: uuid.UUID) -> None:
    """
    The full ingestion pipeline for one document. Idempotent-ish: if run
    twice for the same document, chunks are re-created (old Postgres rows
    replaced via cascade delete + re-insert, old Qdrant points overwritten by
    id) so retrying a failed job is always safe.
    """
    start = time.perf_counter()
    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Document).where(Document.id == document_id))
        document = result.scalar_one_or_none()
        if document is None:
            logger.error("ingestion_document_not_found", document_id=str(document_id))
            return

        document.status = DocumentStatus.PROCESSING
        await db.commit()

        try:
            segments = parse_document(document.storage_path, document.doc_type)
            chunks = chunk_segments(segments)

            if not chunks:
                raise ParsingError("Parsing succeeded but produced zero chunks.")

            embeddings = await embed_texts([c.content for c in chunks])

            # Wipe any previous chunks for this document (re-ingestion case).
            await db.execute(
                text("DELETE FROM chunks WHERE document_id = :doc_id"), {"doc_id": str(document_id)}
            )

            chunk_rows = []
            qdrant_points = []
            for chunk, vector in zip(chunks, embeddings, strict=True):
                chunk_id = uuid.uuid4()
                chunk_rows.append(
                    Chunk(
                        id=chunk_id,
                        document_id=document.id,
                        content=chunk.content,
                        chunk_index=chunk.chunk_index,
                        page_number=chunk.page_number,
                        section_title=chunk.section_title,
                        token_count=chunk.token_count,
                    )
                )
                qdrant_points.append(
                    {
                        "id": chunk_id,
                        "vector": vector,
                        "payload": {
                            "document_id": str(document.id),
                            "owner_id": str(document.owner_id),
                            "doc_type": document.doc_type.value,
                            "filename": document.filename,
                            "content": chunk.content,
                            "page_number": chunk.page_number,
                            "section_title": chunk.section_title,
                        },
                    }
                )

            db.add_all(chunk_rows)
            await db.flush()

            # Populate the full-text search_vector column for keyword search.
            await db.execute(
                text(
                    "UPDATE chunks SET search_vector = to_tsvector('english', content) "
                    "WHERE document_id = :doc_id"
                ),
                {"doc_id": str(document_id)},
            )

            await upsert_chunks(qdrant_points)

            document.status = DocumentStatus.COMPLETED
            document.chunk_count = len(chunk_rows)
            document.page_count = max((c.page_number or 0 for c in chunks), default=None) or None
            document.error_message = None
            await db.commit()

            INGESTION_JOBS_TOTAL.labels(doc_type=document.doc_type.value, status="completed").inc()
            logger.info(
                "ingestion_completed",
                document_id=str(document_id),
                chunk_count=len(chunk_rows),
                duration_s=round(time.perf_counter() - start, 2),
            )

        except Exception as exc:
            await db.rollback()
            document.status = DocumentStatus.FAILED
            document.error_message = str(exc)[:2000]
            await db.commit()
            INGESTION_JOBS_TOTAL.labels(doc_type=document.doc_type.value, status="failed").inc()
            logger.error("ingestion_failed", document_id=str(document_id), error=str(exc))
