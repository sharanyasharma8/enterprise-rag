"""Shared document storage for local development and horizontally scaled deployments."""

import asyncio
import os
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import boto3
from botocore.config import Config

from app.config import get_settings

settings = get_settings()
_s3_client = None


def _get_s3_client():
    """Create one thread-safe boto3 client per process."""
    global _s3_client
    if _s3_client is None:
        _s3_client = boto3.client(
            "s3",
            endpoint_url=settings.S3_ENDPOINT_URL,
            region_name=settings.S3_REGION,
            aws_access_key_id=settings.S3_ACCESS_KEY_ID or None,
            aws_secret_access_key=settings.S3_SECRET_ACCESS_KEY or None,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                retries={"max_attempts": 4, "mode": "standard"},
            ),
        )
    return _s3_client


def object_key_for_document(document_id: str, extension: str) -> str:
    """Generate an object key from server-owned identifiers, never a user filename."""
    return f"documents/{document_id}.{extension.lstrip('.').lower()}"


async def persist_upload(local_path: str, document_id: str, extension: str) -> str:
    """Persist a validated local temp file and return its durable storage locator."""
    if settings.STORAGE_BACKEND == "local":
        return local_path

    key = object_key_for_document(document_id, extension)
    await asyncio.to_thread(
        _get_s3_client().upload_file,
        local_path,
        settings.S3_BUCKET,
        key,
    )
    return key


@asynccontextmanager
async def open_document(storage_path: str) -> AsyncIterator[str]:
    """Yield a local path for parsers, downloading S3 objects to a temp file if needed."""
    if settings.STORAGE_BACKEND == "local":
        if not os.path.isfile(storage_path):
            raise FileNotFoundError(f"Stored document was not found: {storage_path}")
        yield storage_path
        return

    suffix = Path(storage_path).suffix
    descriptor, local_path = tempfile.mkstemp(prefix="rag-document-", suffix=suffix)
    os.close(descriptor)
    try:
        await asyncio.to_thread(
            _get_s3_client().download_file,
            settings.S3_BUCKET,
            storage_path,
            local_path,
        )
        yield local_path
    finally:
        try:
            os.remove(local_path)
        except FileNotFoundError:
            pass


async def delete_stored_document(storage_path: str) -> None:
    """Delete a local document or a durable object-store document."""
    if settings.STORAGE_BACKEND == "local":
        try:
            os.remove(storage_path)
        except FileNotFoundError:
            pass
        return

    await asyncio.to_thread(
        _get_s3_client().delete_object,
        Bucket=settings.S3_BUCKET,
        Key=storage_path,
    )


async def close_storage_client() -> None:
    """Close the boto3 client during graceful process shutdown."""
    global _s3_client
    if _s3_client is not None:
        await asyncio.to_thread(_s3_client.close)
        _s3_client = None
