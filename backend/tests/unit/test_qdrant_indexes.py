from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.retrieval import vector_store


@pytest.mark.asyncio
async def test_ensure_collection_adds_missing_indexes_to_existing_collection(monkeypatch):
    collection_name = vector_store.settings.QDRANT_COLLECTION
    client = SimpleNamespace(
        get_collections=AsyncMock(
            return_value=SimpleNamespace(
                collections=[SimpleNamespace(name=collection_name)]
            )
        ),
        get_collection=AsyncMock(
            return_value=SimpleNamespace(payload_schema={"owner_id": object()})
        ),
        create_payload_index=AsyncMock(),
    )
    monkeypatch.setattr(vector_store, "get_qdrant_client", lambda: client)

    await vector_store.ensure_collection()

    indexed_fields = {
        call.kwargs["field_name"]
        for call in client.create_payload_index.await_args_list
    }
    assert indexed_fields == {"document_id", "doc_type", "page_number", "section_title"}
