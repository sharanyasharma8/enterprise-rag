import os
import uuid

import pytest
from qdrant_client import models

from app.retrieval import vector_store


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_SERVICE_TESTS") != "1",
    reason="Requires live Qdrant service; set RUN_LIVE_SERVICE_TESTS=1.",
)


@pytest.mark.asyncio
async def test_qdrant_owner_and_section_filters_against_live_service(monkeypatch):
    collection = f"rag-live-test-{uuid.uuid4().hex[:10]}"
    monkeypatch.setattr(vector_store.settings, "QDRANT_COLLECTION", collection)
    monkeypatch.setattr(vector_store.settings, "QDRANT_VECTOR_SIZE", 3)
    monkeypatch.setattr(vector_store, "_client", None)
    client = vector_store.get_qdrant_client()
    owner_id = uuid.uuid4()
    other_owner_id = uuid.uuid4()
    document_id = uuid.uuid4()

    try:
        await vector_store.ensure_collection()
        await client.upsert(
            collection_name=collection,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=[0.1, 0.2, 0.3],
                    payload={
                        "owner_id": str(owner_id),
                        "document_id": str(document_id),
                        "doc_type": "pdf",
                        "content": "travel policy",
                        "filename": "owner.pdf",
                        "page_number": 2,
                        "section_title": "Travel Allowances",
                    },
                ),
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=[0.1, 0.2, 0.3],
                    payload={
                        "owner_id": str(other_owner_id),
                        "document_id": str(uuid.uuid4()),
                        "doc_type": "pdf",
                        "content": "other tenant content",
                        "filename": "other.pdf",
                        "page_number": 2,
                        "section_title": "Travel Allowances",
                    },
                ),
            ],
            wait=True,
        )

        hits = await vector_store.vector_search(
            query_vector=[0.1, 0.2, 0.3],
            owner_id=owner_id,
            limit=10,
            document_ids=[document_id],
            doc_types=["pdf"],
            page_number=2,
            section_title="Travel Allowances",
        )

        assert len(hits) == 1
        assert hits[0].payload["owner_id"] == str(owner_id)
        assert hits[0].payload["filename"] == "owner.pdf"
    finally:
        await client.delete_collection(collection_name=collection)
        await client.close()
        monkeypatch.setattr(vector_store, "_client", None)
