import os

import pytest
from sqlalchemy import text

from app.db.session import AsyncSessionLocal, Base, engine
from app.models.models import Chunk, Document, DocumentStatus, DocumentType, User
from app.retrieval.keyword_search import keyword_search


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_SERVICE_TESTS") != "1",
    reason="Requires live PostgreSQL service; set RUN_LIVE_SERVICE_TESTS=1.",
)


@pytest.mark.asyncio
async def test_postgres_keyword_search_enforces_owner_and_metadata_filters():
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.drop_all)
        await connection.run_sync(Base.metadata.create_all)

    try:
        async with AsyncSessionLocal() as db:
            owner = User(email="owner@example.test", hashed_password="hash", full_name="Owner")
            other = User(email="other@example.test", hashed_password="hash", full_name="Other")
            db.add_all([owner, other])
            await db.flush()

            owner_document = Document(
                owner_id=owner.id,
                filename="owner-policy.pdf",
                storage_path="documents/owner.pdf",
                doc_type=DocumentType.PDF,
                status=DocumentStatus.COMPLETED,
            )
            other_document = Document(
                owner_id=other.id,
                filename="other-policy.pdf",
                storage_path="documents/other.pdf",
                doc_type=DocumentType.PDF,
                status=DocumentStatus.COMPLETED,
            )
            db.add_all([owner_document, other_document])
            await db.flush()

            db.add_all(
                [
                    Chunk(
                        document_id=owner_document.id,
                        content="Annual travel policy permits a meal allowance of USD 65.",
                        chunk_index=0,
                        page_number=2,
                        section_title="Travel Allowances",
                    ),
                    Chunk(
                        document_id=other_document.id,
                        content="Annual travel policy permits a meal allowance of USD 999.",
                        chunk_index=0,
                        page_number=2,
                        section_title="Travel Allowances",
                    ),
                ]
            )
            await db.flush()
            await db.execute(
                text(
                    "UPDATE chunks SET search_vector = to_tsvector('english', content)"
                )
            )
            await db.commit()

            hits = await keyword_search(
                db,
                query="annual travel meal allowance",
                owner_id=owner.id,
                limit=10,
                doc_types=["pdf"],
                page_number=2,
                section_title="Travel Allowances",
            )

            assert len(hits) == 1
            assert hits[0][0].document_id == owner_document.id
            assert hits[0][0].document.filename == "owner-policy.pdf"
    finally:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.drop_all)
