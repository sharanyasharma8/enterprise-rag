import asyncio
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
from app.retrieval.vector_store import delete_document_vectors, upsert_chunks
from app.storage.documents import open_document

logger = get_logger("ingestion")


async def process_document(document_id: uuid.UUID) -> None:
    """Parse, chunk, embed, and index a document, replacing any prior index."""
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
            async with open_document(document.storage_path) as local_path:
                # Parsing is synchronous and can block the event loop in inline
                # demo mode; move file/CPU work to the default thread pool.
                segments = await asyncio.to_thread(parse_document, local_path, document.doc_type)
            chunks = chunk_segments(segments)
            if not chunks:
                raise ParsingError("Parsing succeeded but produced zero chunks.")

            embeddings = await embed_texts([chunk.content for chunk in chunks])

            # Chunk IDs are newly generated on each run, so upsert alone cannot
            # replace old Qdrant points. Remove the prior document index first.
            await delete_document_vectors(document.id)

            await db.execute(
                text("DELETE FROM chunks WHERE document_id = :doc_id"),
                {"doc_id": str(document_id)},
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
            await db.execute(
                text(
                    "UPDATE chunks SET search_vector = to_tsvector('english', content) "
                    "WHERE document_id = :doc_id"
                ),
                {"doc_id": str(document_id)},
            )
            await db.commit()

            # The SQL rows are committed first. If Qdrant is temporarily
            # unavailable, keyword search remains usable and a retry can rebuild
            # the vector index without leaving stale vectors from the old run.
            await upsert_chunks(qdrant_points)

            document.status = DocumentStatus.COMPLETED
            document.chunk_count = len(chunk_rows)
            document.page_count = max((chunk.page_number or 0 for chunk in chunks), default=None) or None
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
            # Re-query after rollback because the transaction may have expired
            # the in-memory document state.
            failed_document = await db.get(Document, document_id)
            if failed_document is not None:
                failed_document.status = DocumentStatus.FAILED
                failed_document.error_message = str(exc)[:2000]
                await db.commit()
                INGESTION_JOBS_TOTAL.labels(
                    doc_type=failed_document.doc_type.value, status="failed"
                ).inc()
            logger.error("ingestion_failed", document_id=str(document_id), error=str(exc))
            # Let the Celery task wrapper apply its configured retry policy.
            raise
