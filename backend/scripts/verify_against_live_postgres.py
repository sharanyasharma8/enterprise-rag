"""
Ad-hoc verification script (not part of the pytest suite) -- exercises the
real ORM models and the Postgres full-text keyword search against a live
database, which the mocked unit tests can't catch bugs in (parameter
binding, relationship loading, actual tsvector/GIN behavior, etc).
"""
import asyncio
import uuid

from sqlalchemy import text

from app.db.session import AsyncSessionLocal
from app.models.models import Chunk, Document, DocumentStatus, DocumentType, User
from app.retrieval.keyword_search import keyword_search


async def main():
    async with AsyncSessionLocal() as db:
        user = User(email="verify@acme.com", hashed_password="not-a-real-hash", full_name="Verify User")
        db.add(user)
        await db.flush()

        doc = Document(
            owner_id=user.id,
            filename="handbook.pdf",
            storage_path="/tmp/handbook.pdf",
            doc_type=DocumentType.PDF,
            status=DocumentStatus.COMPLETED,
            size_bytes=1234,
        )
        db.add(doc)
        await db.flush()

        chunks_data = [
            ("All full-time employees accrue 1.5 days of PTO per month, capped at 24 days per year.", 1, None),
            ("Expense reports must be submitted within 30 days via the Concur portal.", 2, None),
            ("Remote employees may work from any location within their home country.", 3, None),
        ]
        chunk_ids = []
        for content, page, section in chunks_data:
            chunk_id = uuid.uuid4()
            chunk_ids.append(chunk_id)
            db.add(
                Chunk(
                    id=chunk_id,
                    document_id=doc.id,
                    content=content,
                    chunk_index=page - 1,
                    page_number=page,
                    section_title=section,
                    token_count=len(content.split()),
                )
            )
        await db.flush()

        await db.execute(
            text("UPDATE chunks SET search_vector = to_tsvector('english', content) WHERE document_id = :doc_id"),
            {"doc_id": str(doc.id)},
        )
        await db.commit()
        print(f"Inserted user={user.id} document={doc.id} chunks={len(chunk_ids)}")

        # Now run REAL keyword search (the exact function used by hybrid_retrieve)
        results = await keyword_search(db, query="PTO accrue", owner_id=user.id, limit=5)
        print(f"\nkeyword_search('PTO accrue') returned {len(results)} result(s):")
        for chunk, rank in results:
            print(f"  rank={rank:.4f} page={chunk.page_number} content={chunk.content[:60]!r}")
            print(f"    -> chunk.document.filename = {chunk.document.filename}")  # exercises joinedload

        assert len(results) >= 1, "Expected at least one keyword match for 'PTO accrue'"
        assert "PTO" in results[0][0].content
        assert results[0][0].document.filename == "handbook.pdf"

        results2 = await keyword_search(db, query="expense reports Concur", owner_id=user.id, limit=5)
        print(f"\nkeyword_search('expense reports Concur') returned {len(results2)} result(s):")
        for chunk, rank in results2:
            print(f"  rank={rank:.4f} page={chunk.page_number} content={chunk.content[:60]!r}")

        assert len(results2) >= 1
        assert "Expense" in results2[0][0].content or "expense" in results2[0][0].content.lower()

        # Verify owner isolation: a different owner_id should see nothing
        results3 = await keyword_search(db, query="PTO", owner_id=uuid.uuid4(), limit=5)
        assert results3 == [], "keyword_search leaked results across owners!"
        print("\nOwner isolation check passed: different owner_id sees zero results.")

        print("\nAll real-Postgres ORM + keyword search checks PASSED.")


if __name__ == "__main__":
    asyncio.run(main())
