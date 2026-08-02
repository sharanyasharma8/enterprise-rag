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
) -> list[tuple[Chunk, float]]:
    """
    Native Postgres full-text search using `ts_rank_cd` over the chunk's
    precomputed `search_vector` column (GIN-indexed). This is the "keyword"
    leg of hybrid retrieval -- it catches exact terms (product codes, acronyms,
    proper nouns) that dense embeddings can under-weight.
    """
    stmt = (
        select(Chunk, text("ts_rank_cd(chunks.search_vector, plainto_tsquery('english', :query)) AS rank"))
        .join(Document, Document.id == Chunk.document_id)
        .options(joinedload(Chunk.document))
        .where(Document.owner_id == owner_id)
        .where(text("chunks.search_vector @@ plainto_tsquery('english', :query)"))
    )
    if document_ids:
        stmt = stmt.where(Chunk.document_id.in_(document_ids))

    stmt = stmt.order_by(text("rank DESC")).limit(limit)
    result = await db.execute(stmt, {"query": query})
    return [(row[0], float(row[1])) for row in result.all()]
