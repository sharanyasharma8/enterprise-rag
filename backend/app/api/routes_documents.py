import os
import tempfile
import uuid
import zipfile

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.deps import get_current_user
from app.config import get_settings
from app.db.session import get_db
from app.ingestion.dispatch import doc_type_from_extension
from app.ingestion.parsers.base import ParsingError
from app.logging_conf import get_logger
from app.models.models import Document, DocumentStatus, DocumentType, User
from app.retrieval.vector_store import delete_document_vectors
from app.schemas.schemas import DocumentListResponse, DocumentOut, DocumentUploadResponse
from app.storage.documents import delete_stored_document, persist_upload

router = APIRouter(prefix="/documents", tags=["documents"])
settings = get_settings()
logger = get_logger("documents_api")
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_MAX_EXPANDED_UPLOAD_BYTES = settings.MAX_UPLOAD_MB * 20 * 1024 * 1024
_REQUIRED_PACKAGE_FILES = {
    DocumentType.DOCX: "word/document.xml",
    DocumentType.PPTX: "ppt/presentation.xml",
    DocumentType.XLSX: "xl/workbook.xml",
}


def _safe_display_filename(filename: str) -> str:
    """Keep only a display name; never use client-supplied path components on disk."""
    normalized = filename.replace("\\", "/").split("/")[-1]
    cleaned = "".join(char for char in normalized if ord(char) >= 32 and ord(char) != 127)
    cleaned = cleaned.strip().strip(".")
    if not cleaned:
        raise HTTPException(status_code=400, detail="File must have a valid filename")
    return cleaned[:512]


def _validate_document_file(path: str, doc_type: DocumentType) -> None:
    """Check basic file signatures and OOXML package structure before parsing."""
    if doc_type == DocumentType.PDF:
        with open(path, "rb") as file_handle:
            if not file_handle.read(5).startswith(b"%PDF-"):
                raise HTTPException(status_code=415, detail="Uploaded file is not a valid PDF.")
        return

    if not zipfile.is_zipfile(path):
        raise HTTPException(status_code=415, detail="Uploaded Office document is not a valid ZIP package.")

    try:
        with zipfile.ZipFile(path) as archive:
            expanded_size = sum(member.file_size for member in archive.infolist())
            if expanded_size > _MAX_EXPANDED_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Expanded document exceeds the processing size limit.")
            required_member = _REQUIRED_PACKAGE_FILES[doc_type]
            if required_member not in archive.namelist():
                raise HTTPException(
                    status_code=415,
                    detail=f"Uploaded file does not contain the required {doc_type.value.upper()} package data.",
                )
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=415, detail="Uploaded Office document is corrupted.") from exc


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    file: UploadFile,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentUploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="File must have a filename")

    display_filename = _safe_display_filename(file.filename)
    try:
        doc_type = doc_type_from_extension(display_filename)
    except ParsingError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"{exc}. Allowed types: {', '.join(settings.ALLOWED_EXTENSIONS)}",
        ) from exc

    # Render services have separate filesystems. In S3 mode the API stages
    # uploads in /tmp, then stores them in the shared object bucket.
    upload_root = (
        settings.UPLOAD_DIR
        if settings.STORAGE_BACKEND == "local"
        else os.path.join(tempfile.gettempdir(), "rag-upload-staging")
    )
    os.makedirs(upload_root, exist_ok=True)
    document_id = uuid.uuid4()
    local_path = os.path.join(upload_root, f"{document_id}.{doc_type.value}")
    durable_storage_path: str | None = None
    bytes_written = 0

    try:
        with open(local_path, "wb") as destination:
            while chunk := await file.read(_UPLOAD_CHUNK_BYTES):
                bytes_written += len(chunk)
                if bytes_written > settings.MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {settings.MAX_UPLOAD_MB}MB limit",
                    )
                destination.write(chunk)

        if bytes_written == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        _validate_document_file(local_path, doc_type)
        durable_storage_path = await persist_upload(local_path, str(document_id), doc_type.value)

        document = Document(
            id=document_id,
            owner_id=current_user.id,
            filename=display_filename,
            storage_path=durable_storage_path,
            doc_type=doc_type,
            status=DocumentStatus.PENDING,
            size_bytes=bytes_written,
        )
        db.add(document)
        await db.commit()

        if settings.STORAGE_BACKEND == "s3" and os.path.exists(local_path):
            os.remove(local_path)

        if settings.INGESTION_MODE == "inline":
            # Free demo mode has no worker or queue. Process in the API process
            # after the 202 response; Compose/production retain the Celery worker.
            from app.ingestion.pipeline import process_document

            background_tasks.add_task(process_document, document_id)
            logger.info(
                "document_ingestion_scheduled_inline",
                document_id=str(document_id),
                filename=display_filename,
            )
        else:
            # Import Celery lazily so demo mode never requires a broker or worker.
            from app.ingestion.tasks import ingest_document_task

            try:
                ingest_document_task.delay(str(document_id))
            except Exception as exc:
                document.status = DocumentStatus.FAILED
                document.error_message = "Ingestion worker could not be reached."
                await db.commit()
                logger.error(
                    "document_ingestion_enqueue_failed",
                    document_id=str(document_id),
                    error=str(exc),
                )
                raise HTTPException(
                    status_code=503,
                    detail="Document was stored but could not be queued for ingestion.",
                ) from exc

            logger.info(
                "document_upload_queued",
                document_id=str(document_id),
                filename=display_filename,
            )
        return DocumentUploadResponse(
            document_id=document_id,
            filename=display_filename,
            status=DocumentStatus.PENDING,
        )
    except Exception:
        await db.rollback()
        if os.path.exists(local_path):
            os.remove(local_path)

        if durable_storage_path and durable_storage_path != local_path:
            persisted = await db.get(Document, document_id)
            if persisted is None:
                await delete_stored_document(durable_storage_path)
        raise
    finally:
        await file.close()


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    status_filter: DocumentStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentListResponse:
    statement = select(Document).where(Document.owner_id == current_user.id)
    count_statement = (
        select(func.count()).select_from(Document).where(Document.owner_id == current_user.id)
    )

    if status_filter is not None:
        statement = statement.where(Document.status == status_filter)
        count_statement = count_statement.where(Document.status == status_filter)

    total = (await db.execute(count_statement)).scalar_one()
    result = await db.execute(
        statement.order_by(Document.created_at.desc()).limit(limit).offset(offset)
    )
    items = result.scalars().all()

    return DocumentListResponse(total=total, items=[DocumentOut.model_validate(item) for item in items])


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Document:
    result = await db.execute(
        select(Document).where(Document.id == document_id, Document.owner_id == current_user.id)
    )
    document = result.scalar_one_or_none()
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return document


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    result = await db.execute(
        select(Document).where(Document.id == document_id, Document.owner_id == current_user.id)
    )
    document = result.scalar_one_or_none()
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    storage_path = document.storage_path
    await delete_document_vectors(document_id)
    await db.delete(document)
    await db.commit()

    try:
        await delete_stored_document(storage_path)
    except Exception as exc:
        logger.error(
            "document_storage_delete_failed",
            document_id=str(document_id),
            error=str(exc),
        )
