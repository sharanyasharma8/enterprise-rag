"""
Exercises app.ingestion.pipeline.process_document end-to-end against real
Postgres (the actual insert/update statements, the DELETE-then-reinsert
re-ingestion path, the search_vector UPDATE) with only the two external
network services (OpenAI, Qdrant) mocked out.
"""
import asyncio
import os
import uuid
from unittest.mock import AsyncMock, patch

from sqlalchemy import select

from app.db.session import AsyncSessionLocal
from app.models.models import Document, DocumentStatus, DocumentType, User

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures")


class _OfflineWordEncoding:
    """Substitute for tiktoken's cl100k_base that needs no network access --
    this sandbox blocks the domain tiktoken fetches its BPE file from. Real
    token counts will differ slightly from production, but chunk splitting
    and text round-tripping behave equivalently for this verification run."""

    def encode(self, text: str) -> list[str]:
        return text.split(" ")

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


async def main():
    async with AsyncSessionLocal() as db:
        user = User(email="pipeline-verify@acme.com", hashed_password="x")
        db.add(user)
        await db.flush()

        doc_id = uuid.uuid4()
        doc = Document(
            id=doc_id,
            owner_id=user.id,
            filename="acme_employee_handbook.pdf",
            storage_path=os.path.join(FIXTURES_DIR, "acme_employee_handbook.pdf"),
            doc_type=DocumentType.PDF,
            status=DocumentStatus.PENDING,
            size_bytes=2380,
        )
        db.add(doc)
        await db.commit()
        print(f"Created document {doc_id} in PENDING state.")

    fake_vector = [0.01] * 1536

    async def _fake_embed_texts(texts):
        return [fake_vector for _ in texts]

    with (
        patch("app.ingestion.chunking._get_encoding", return_value=_OfflineWordEncoding()),
        patch("app.ingestion.pipeline.embed_texts", new=AsyncMock(side_effect=_fake_embed_texts)),
        patch("app.ingestion.pipeline.upsert_chunks", new=AsyncMock(return_value=None)),
    ):
        from app.ingestion.pipeline import process_document

        await process_document(doc_id)

    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Document).where(Document.id == doc_id))
        doc = result.scalar_one()
        print(f"\nAfter pipeline run: status={doc.status.value} chunk_count={doc.chunk_count} "
              f"page_count={doc.page_count} error={doc.error_message}")

        assert doc.status == DocumentStatus.COMPLETED, f"Expected COMPLETED, got {doc.status} ({doc.error_message})"
        assert doc.chunk_count >= 3, f"Expected at least 3 chunks (one per PDF page), got {doc.chunk_count}"
        assert doc.page_count == 3

        from sqlalchemy import text as sqltext

        chunk_rows = (
            await db.execute(sqltext("SELECT page_number, search_vector IS NOT NULL AS has_vector FROM chunks WHERE document_id = :d ORDER BY chunk_index"), {"d": str(doc_id)})
        ).all()
        print(f"Chunk rows: {chunk_rows}")
        assert len(chunk_rows) == doc.chunk_count
        assert all(has_vector for _page, has_vector in chunk_rows), "search_vector was not populated for all chunks!"
        assert set(r[0] for r in chunk_rows) == {1, 2, 3}, "Expected chunks covering all 3 PDF pages"

    print("\nEnd-to-end ingestion pipeline check against real Postgres PASSED.")


if __name__ == "__main__":
    asyncio.run(main())
