import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.models.models import DocumentStatus, DocumentType, MessageRole


# ---------- Auth ----------
class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    full_name: str | None = None

    @field_validator("password")
    @classmethod
    def password_must_fit_bcrypt(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must be at most 72 UTF-8 bytes for bcrypt.")
        return value


class UserLogin(BaseModel):
    email: EmailStr
    password: str

    @field_validator("password")
    @classmethod
    def password_must_fit_bcrypt(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must be at most 72 UTF-8 bytes for bcrypt.")
        return value


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    email: EmailStr
    full_name: str | None
    is_admin: bool
    created_at: datetime


class Token(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class TokenRefreshRequest(BaseModel):
    refresh_token: str


# ---------- Documents ----------
class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    filename: str
    doc_type: DocumentType
    status: DocumentStatus
    error_message: str | None
    size_bytes: int
    page_count: int | None
    chunk_count: int
    doc_metadata: dict
    created_at: datetime
    updated_at: datetime


class DocumentUploadResponse(BaseModel):
    document_id: uuid.UUID
    filename: str
    status: DocumentStatus
    message: str = "Document accepted and queued for asynchronous ingestion."


class DocumentListResponse(BaseModel):
    total: int
    items: list[DocumentOut]


# ---------- Chat ----------
class ChatSessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    title: str | None
    created_at: datetime
    updated_at: datetime


class Citation(BaseModel):
    document_id: uuid.UUID
    chunk_id: uuid.UUID
    filename: str
    page_number: int | None = None
    section_title: str | None = None
    snippet: str
    score: float


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    role: MessageRole
    content: str
    citations: list[Citation] | None = None
    created_at: datetime


class MetadataFilter(BaseModel):
    """Optional structured filters applied on top of hybrid retrieval."""

    document_ids: list[uuid.UUID] | None = None
    doc_types: list[DocumentType] | None = None
    page_number: int | None = Field(default=None, ge=1)
    section_title: str | None = Field(default=None, min_length=1, max_length=512)


class ChatRequest(BaseModel):
    session_id: uuid.UUID | None = None
    message: str = Field(min_length=1, max_length=8000)
    filters: MetadataFilter | None = None
    stream: bool = True
    top_k: int | None = Field(default=None, ge=1, le=20)


class ChatResponse(BaseModel):
    session_id: uuid.UUID
    answer: str
    citations: list[Citation]
    latency_ms: dict[str, float]
