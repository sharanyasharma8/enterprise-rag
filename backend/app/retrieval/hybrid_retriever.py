"""
Hybrid retrieval: run dense (Qdrant) and sparse/keyword (Postgres full-text)
search in parallel, then merge with Reciprocal Rank Fusion (RRF).

Why RRF instead of a weighted score blend: vector cosine similarity and
Postgres ts_rank live on completely different, non-comparable scales, so
averaging raw scores is misleading. RRF only uses each result's *rank*
within its own list, which sidesteps the scale problem entirely and is the
standard approach used by e.g. Elasticsearch's hybrid search and most
production RAG systems.
"""
import uuid
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.retrieval.embeddings import embed_query
from app.retrieval.keyword_search import keyword_search
from app.retrieval.vector_store import vector_search

settings = get_settings()

_RRF_K = 60  # standard smoothing constant from the original RRF paper


@dataclass
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    content: str
    page_number: int | None
    section_title: str | None
    filename: str
    doc_type: str
    vector_rank: int | None
    keyword_rank: int | None
    fused_score: float


async def hybrid_retrieve(
    db: AsyncSession,
    query: str,
    owner_id: uuid.UUID,
    document_ids: list[uuid.UUID] | None = None,
    doc_types: list[str] | None = None,
    page_number: int | None = None,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    top_k = top_k or settings.RETRIEVAL_TOP_K

    query_vector = await embed_query(query)

    vector_hits = await vector_search(
        query_vector=query_vector,
        owner_id=owner_id,
        limit=top_k,
        document_ids=document_ids,
        doc_types=doc_types,
        page_number=page_number,
    )
    keyword_hits = await keyword_search(db, query=query, owner_id=owner_id, limit=top_k, document_ids=document_ids)

    fused: dict[str, RetrievedChunk] = {}
    scores: dict[str, float] = {}

    for rank, point in enumerate(vector_hits, start=1):
        cid = str(point.id)
        payload = point.payload or {}
        fused[cid] = RetrievedChunk(
            chunk_id=uuid.UUID(cid),
            document_id=uuid.UUID(payload["document_id"]),
            content=payload["content"],
            page_number=payload.get("page_number"),
            section_title=payload.get("section_title"),
            filename=payload.get("filename", ""),
            doc_type=payload.get("doc_type", ""),
            vector_rank=rank,
            keyword_rank=None,
            fused_score=0.0,
        )
        scores[cid] = scores.get(cid, 0.0) + settings.HYBRID_ALPHA * (1.0 / (_RRF_K + rank))

    for rank, (chunk, _rank_score) in enumerate(keyword_hits, start=1):
        cid = str(chunk.id)
        if cid not in fused:
            fused[cid] = RetrievedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                content=chunk.content,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                filename=chunk.document.filename if chunk.document else "",
                doc_type=chunk.document.doc_type.value if chunk.document else "",
                vector_rank=None,
                keyword_rank=rank,
                fused_score=0.0,
            )
        else:
            fused[cid].keyword_rank = rank
        scores[cid] = scores.get(cid, 0.0) + (1 - settings.HYBRID_ALPHA) * (1.0 / (_RRF_K + rank))

    for cid, chunk in fused.items():
        chunk.fused_score = scores[cid]

    ranked = sorted(fused.values(), key=lambda c: c.fused_score, reverse=True)
    return ranked[:top_k]
