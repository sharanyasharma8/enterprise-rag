import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.storage import documents


@pytest.mark.asyncio
async def test_local_storage_returns_local_path_and_opens_file(tmp_path, monkeypatch):
    monkeypatch.setattr(documents.settings, "STORAGE_BACKEND", "local")
    path = tmp_path / "document.pdf"
    path.write_bytes(b"%PDF-1.7")

    stored = await documents.persist_upload(str(path), "doc-id", "pdf")
    assert stored == str(path)

    async with documents.open_document(stored) as opened:
        assert opened == str(path)
        assert Path(opened).read_bytes() == b"%PDF-1.7"


@pytest.mark.asyncio
async def test_s3_upload_uses_server_generated_document_key(tmp_path, monkeypatch):
    monkeypatch.setattr(documents.settings, "STORAGE_BACKEND", "s3")
    monkeypatch.setattr(documents.settings, "S3_BUCKET", "rag-private")
    client = SimpleNamespace(upload_file=Mock())
    monkeypatch.setattr(documents, "_s3_client", client)

    path = tmp_path / "source.pdf"
    path.write_bytes(b"%PDF-1.7")

    key = await documents.persist_upload(str(path), "abc-123", ".PDF")

    assert key == "documents/abc-123.pdf"
    client.upload_file.assert_called_once_with(str(path), "rag-private", key)


@pytest.mark.asyncio
async def test_s3_document_is_downloaded_to_temp_and_removed_after_use(monkeypatch):
    monkeypatch.setattr(documents.settings, "STORAGE_BACKEND", "s3")
    monkeypatch.setattr(documents.settings, "S3_BUCKET", "rag-private")

    def download_file(bucket, key, destination):
        assert bucket == "rag-private"
        assert key == "documents/abc-123.pdf"
        with open(destination, "wb") as file_handle:
            file_handle.write(b"%PDF-1.7")

    client = SimpleNamespace(download_file=Mock(side_effect=download_file))
    monkeypatch.setattr(documents, "_s3_client", client)

    local_path = None
    async with documents.open_document("documents/abc-123.pdf") as opened:
        local_path = opened
        assert os.path.isfile(opened)
        assert Path(opened).read_bytes() == b"%PDF-1.7"

    assert local_path is not None
    assert not os.path.exists(local_path)
    client.download_file.assert_called_once()


@pytest.mark.asyncio
async def test_s3_delete_removes_object(monkeypatch):
    monkeypatch.setattr(documents.settings, "STORAGE_BACKEND", "s3")
    monkeypatch.setattr(documents.settings, "S3_BUCKET", "rag-private")
    client = SimpleNamespace(delete_object=Mock())
    monkeypatch.setattr(documents, "_s3_client", client)

    await documents.delete_stored_document("documents/abc-123.pdf")

    client.delete_object.assert_called_once_with(
        Bucket="rag-private",
        Key="documents/abc-123.pdf",
    )
