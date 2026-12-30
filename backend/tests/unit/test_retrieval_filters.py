import uuid
from unittest.mock import AsyncMock

import pytest

from app.retrieval import hybrid_retriever


@pytest.mark.asyncio
async def test_metadata_filters_are_applied_to_both_retrieval_legs(monkeypatch):
    owner_id = uuid.uuid4()
    document_id = uuid.uuid4()
    vector_search = AsyncMock(return_value=[])
    keyword_search = AsyncMock(return_value=[])

    monkeypatch.setattr(hybrid_retriever, "embed_query", AsyncMock(return_value=[0.1]))
    monkeypatch.setattr(hybrid_retriever, "vector_search", vector_search)
    monkeypatch.setattr(hybrid_retriever, "keyword_search", keyword_search)

    await hybrid_retriever.hybrid_retrieve(
        db=AsyncMock(),
        query="revenue forecast",
        owner_id=owner_id,
        document_ids=[document_id],
        doc_types=["pdf"],
        page_number=4,
        section_title="Financial Results",
        top_k=3,
    )

    expected_filters = {
        "document_ids": [document_id],
        "doc_types": ["pdf"],
        "page_number": 4,
        "section_title": "Financial Results",
    }
    for mock in (vector_search, keyword_search):
        assert mock.await_args.kwargs["owner_id"] == owner_id
        for name, value in expected_filters.items():
            assert mock.await_args.kwargs[name] == value
