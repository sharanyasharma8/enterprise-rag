import uuid

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.models.models import Chunk, Document


async def keyword_search(
    db: AsyncSession,
    query: str,
    owner_id: uuid.UUID,
    limit: int,
    document_ids: list[uuid.UUID] | None = None,
    doc_types: list[str] | None = None,
    page_number: int | None = None,
    section_title: str | None = None,
) -> list[tuple[Chunk, float]]:
    """Postgres full-text search with the same tenant and metadata filters as Qdrant."""
    stmt = (
        select(Chunk, text("ts_rank_cd(chunks.search_vector, plainto_tsquery('english', :query)) AS rank"))
        .join(Document, Document.id == Chunk.document_id)
        .options(joinedload(Chunk.document))
        .where(Document.owner_id == owner_id)
        .where(text("chunks.search_vector @@ plainto_tsquery('english', :query)"))
    )
    if document_ids:
        stmt = stmt.where(Chunk.document_id.in_(document_ids))
    if doc_types:
        stmt = stmt.where(Document.doc_type.in_(doc_types))
    if page_number is not None:
        stmt = stmt.where(Chunk.page_number == page_number)
    if section_title is not None:
        stmt = stmt.where(Chunk.section_title == section_title)

    stmt = stmt.order_by(text("rank DESC")).limit(limit)
    result = await db.execute(stmt, {"query": query})
    return [(row[0], float(row[1])) for row in result.all()]
