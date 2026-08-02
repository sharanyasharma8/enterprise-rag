import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.retrieval import hybrid_retriever


def _vector_point(chunk_id, document_id):
    return SimpleNamespace(
        id=str(chunk_id),
        payload={
            "document_id": str(document_id),
            "content": "vector-hit content",
            "page_number": 1,
            "section_title": None,
            "filename": "doc.pdf",
            "doc_type": "pdf",
        },
    )


def _keyword_chunk(chunk_id, document_id):
    document = SimpleNamespace(filename="doc.pdf", doc_type=SimpleNamespace(value="pdf"))
    chunk = SimpleNamespace(
        id=chunk_id,
        document_id=document_id,
        content="keyword-hit content",
        page_number=2,
        section_title=None,
        document=document,
    )
    return chunk


@pytest.mark.asyncio
async def test_hybrid_retrieve_fuses_vector_and_keyword_results(monkeypatch):
    owner_id = uuid.uuid4()
    doc_id = uuid.uuid4()

    # A chunk that appears in BOTH legs should outrank one that only appears in one leg.
    shared_chunk_id = uuid.uuid4()
    vector_only_id = uuid.uuid4()
    keyword_only_id = uuid.uuid4()

    vector_hits = [_vector_point(shared_chunk_id, doc_id), _vector_point(vector_only_id, doc_id)]
    keyword_hits = [(_keyword_chunk(shared_chunk_id, doc_id), 1.0), (_keyword_chunk(keyword_only_id, doc_id), 0.8)]

    monkeypatch.setattr(hybrid_retriever, "embed_query", AsyncMock(return_value=[0.1, 0.2, 0.3]))
    monkeypatch.setattr(hybrid_retriever, "vector_search", AsyncMock(return_value=vector_hits))
    monkeypatch.setattr(hybrid_retriever, "keyword_search", AsyncMock(return_value=keyword_hits))

    results = await hybrid_retriever.hybrid_retrieve(db=AsyncMock(), query="test", owner_id=owner_id, top_k=10)

    assert results[0].chunk_id == shared_chunk_id  # present in both legs -> highest fused score
    result_ids = {r.chunk_id for r in results}
    assert vector_only_id in result_ids
    assert keyword_only_id in result_ids


@pytest.mark.asyncio
async def test_hybrid_retrieve_respects_top_k(monkeypatch):
    owner_id = uuid.uuid4()
    doc_id = uuid.uuid4()
    vector_hits = [_vector_point(uuid.uuid4(), doc_id) for _ in range(5)]

    monkeypatch.setattr(hybrid_retriever, "embed_query", AsyncMock(return_value=[0.1]))
    monkeypatch.setattr(hybrid_retriever, "vector_search", AsyncMock(return_value=vector_hits))
    monkeypatch.setattr(hybrid_retriever, "keyword_search", AsyncMock(return_value=[]))

    results = await hybrid_retriever.hybrid_retrieve(db=AsyncMock(), query="test", owner_id=owner_id, top_k=2)

    assert len(results) == 2


@pytest.mark.asyncio
async def test_hybrid_retrieve_returns_empty_when_no_hits(monkeypatch):
    monkeypatch.setattr(hybrid_retriever, "embed_query", AsyncMock(return_value=[0.1]))
    monkeypatch.setattr(hybrid_retriever, "vector_search", AsyncMock(return_value=[]))
    monkeypatch.setattr(hybrid_retriever, "keyword_search", AsyncMock(return_value=[]))

    results = await hybrid_retriever.hybrid_retrieve(db=AsyncMock(), query="test", owner_id=uuid.uuid4())

    assert results == []
