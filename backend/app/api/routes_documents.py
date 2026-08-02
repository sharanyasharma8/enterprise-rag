import os
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.deps import get_current_user
from app.config import get_settings
from app.db.session import get_db
from app.ingestion.dispatch import doc_type_from_extension
from app.ingestion.parsers.base import ParsingError
from app.ingestion.tasks import ingest_document_task
from app.logging_conf import get_logger
from app.models.models import Document, DocumentStatus, User
from app.retrieval.vector_store import delete_document_vectors
from app.schemas.schemas import DocumentListResponse, DocumentOut, DocumentUploadResponse

router = APIRouter(prefix="/documents", tags=["documents"])
settings = get_settings()
logger = get_logger("documents_api")


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    file: UploadFile,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentUploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="File must have a filename")

    try:
        doc_type = doc_type_from_extension(file.filename)
    except ParsingError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"{exc}. Allowed types: {', '.join(settings.ALLOWED_EXTENSIONS)}",
        ) from exc

    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > settings.MAX_UPLOAD_MB:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.MAX_UPLOAD_MB}MB limit")

    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    document_id = uuid.uuid4()
    stored_name = f"{document_id}_{file.filename}"
    storage_path = os.path.join(settings.UPLOAD_DIR, stored_name)

    with open(storage_path, "wb") as f:
        f.write(contents)

    document = Document(
        id=document_id,
        owner_id=current_user.id,
        filename=file.filename,
        storage_path=storage_path,
        doc_type=doc_type,
        status=DocumentStatus.PENDING,
        size_bytes=len(contents),
    )
    db.add(document)
    await db.commit()

    # Fire-and-forget: the API returns immediately (202 Accepted) while the
    # Celery worker does the actual parsing/embedding in the background --
    # this is what keeps large-file uploads from blocking the API process.
    ingest_document_task.delay(str(document_id))
    logger.info("document_upload_queued", document_id=str(document_id), filename=file.filename)

    return DocumentUploadResponse(document_id=document_id, filename=file.filename, status=DocumentStatus.PENDING)


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    status_filter: DocumentStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentListResponse:
    stmt = select(Document).where(Document.owner_id == current_user.id)
    count_stmt = select(func.count()).select_from(Document).where(Document.owner_id == current_user.id)

    if status_filter is not None:
        stmt = stmt.where(Document.status == status_filter)
        count_stmt = count_stmt.where(Document.status == status_filter)

    total = (await db.execute(count_stmt)).scalar_one()
    result = await db.execute(stmt.order_by(Document.created_at.desc()).limit(limit).offset(offset))
    items = result.scalars().all()

    return DocumentListResponse(total=total, items=[DocumentOut.model_validate(d) for d in items])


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

    await delete_document_vectors(document_id)  # remove from Qdrant first (idempotent if already gone)
    if os.path.exists(document.storage_path):
        os.remove(document.storage_path)

    await db.delete(document)  # cascades to chunks
    await db.commit()
