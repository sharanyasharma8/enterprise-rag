import json
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.responses import StreamingResponse

from app.auth.deps import get_current_user
from app.chat.citations import extract_cited_sources
from app.chat.memory import append_turns, get_history
from app.chat.rag_chain import generate_answer, stream_answer
from app.config import get_settings
from app.db.session import AsyncSessionLocal, get_db
from app.logging_conf import get_logger
from app.metrics import CHAT_REQUESTS_TOTAL, LLM_LATENCY, RERANK_LATENCY, RETRIEVAL_LATENCY
from app.models.models import ChatSession, Message, MessageRole, User
from app.retrieval.hybrid_retriever import hybrid_retrieve
from app.retrieval.reranker import rerank
from app.schemas.schemas import ChatRequest, ChatResponse, ChatSessionOut, MessageOut

router = APIRouter(prefix="/chat", tags=["chat"])
settings = get_settings()
logger = get_logger("chat_api")


@router.post("/sessions", response_model=ChatSessionOut, status_code=status.HTTP_201_CREATED)
async def create_session(
    current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
) -> ChatSession:
    session = ChatSession(owner_id=current_user.id)
    db.add(session)
    await db.commit()
    await db.refresh(session)
    return session


@router.get("/sessions", response_model=list[ChatSessionOut])
async def list_sessions(
    current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
) -> list[ChatSession]:
    result = await db.execute(
        select(ChatSession)
        .where(ChatSession.owner_id == current_user.id)
        .order_by(ChatSession.updated_at.desc())
    )
    return result.scalars().all()


@router.get("/sessions/{session_id}/messages", response_model=list[MessageOut])
async def get_messages(
    session_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[Message]:
    session = await _get_owned_session(db, session_id, current_user.id)
    result = await db.execute(
        select(Message).where(Message.session_id == session.id).order_by(Message.created_at.asc())
    )
    return result.scalars().all()


async def _get_owned_session(db: AsyncSession, session_id: uuid.UUID, owner_id: uuid.UUID) -> ChatSession:
    result = await db.execute(
        select(ChatSession).where(ChatSession.id == session_id, ChatSession.owner_id == owner_id)
    )
    session = result.scalar_one_or_none()
    if session is None:
        raise HTTPException(status_code=404, detail="Chat session not found")
    return session


async def _run_retrieval(db: AsyncSession, payload: ChatRequest, owner_id: uuid.UUID):
    filters = payload.filters
    t0 = time.perf_counter()
    candidates = await hybrid_retrieve(
        db=db,
        query=payload.message,
        owner_id=owner_id,
        document_ids=filters.document_ids if filters else None,
        doc_types=[doc_type.value for doc_type in filters.doc_types]
        if filters and filters.doc_types
        else None,
        page_number=filters.page_number if filters else None,
        section_title=filters.section_title if filters else None,
        top_k=settings.RETRIEVAL_TOP_K,
    )
    retrieval_ms = (time.perf_counter() - t0) * 1000
    RETRIEVAL_LATENCY.observe(retrieval_ms / 1000)

    t1 = time.perf_counter()
    reranked = rerank(payload.message, candidates, top_k=payload.top_k or settings.RERANK_TOP_K)
    rerank_ms = (time.perf_counter() - t1) * 1000
    RERANK_LATENCY.observe(rerank_ms / 1000)

    return reranked, {"retrieval_ms": round(retrieval_ms, 1), "rerank_ms": round(rerank_ms, 1)}


@router.post("", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ChatResponse:
    """Non-streaming chat endpoint -- returns the full answer + citations in one JSON response."""
    session = await _resolve_session(db, payload.session_id, current_user.id)
    reranked, latency = await _run_retrieval(db, payload, current_user.id)
    history = await get_history(session.id, db)

    t2 = time.perf_counter()
    answer = await generate_answer(history, payload.message, reranked)
    llm_ms = (time.perf_counter() - t2) * 1000
    LLM_LATENCY.observe(llm_ms / 1000)

    citations = extract_cited_sources(answer, reranked)
    await _persist_turn(db, session.id, payload.message, answer, citations)
    CHAT_REQUESTS_TOTAL.labels(status="success").inc()

    return ChatResponse(
        session_id=session.id,
        answer=answer,
        citations=citations,
        latency_ms={**latency, "llm_ms": round(llm_ms, 1)},
    )


@router.post("/stream")
async def chat_stream(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """
    Server-Sent-Events streaming endpoint. A dedicated session is opened
    inside the generator for final persistence so it does not outlive the
    request-scoped DB dependency.
    """
    session = await _resolve_session(db, payload.session_id, current_user.id)
    reranked, latency = await _run_retrieval(db, payload, current_user.id)
    history = await get_history(session.id, db)

    async def event_generator():
        full_answer = ""
        t2 = time.perf_counter()
        try:
            async for token in stream_answer(history, payload.message, reranked):
                full_answer += token
                yield f"event: token\ndata: {json.dumps({'text': token})}\n\n"
        except Exception as exc:
            logger.error("chat_stream_error", error=str(exc))
            yield f"event: error\ndata: {json.dumps({'detail': 'Generation failed'})}\n\n"
            CHAT_REQUESTS_TOTAL.labels(status="error").inc()
            return

        llm_ms = (time.perf_counter() - t2) * 1000
        LLM_LATENCY.observe(llm_ms / 1000)
        citations = extract_cited_sources(full_answer, reranked)

        try:
            async with AsyncSessionLocal() as persistence_db:
                await _persist_turn(
                    persistence_db, session.id, payload.message, full_answer, citations
                )
            CHAT_REQUESTS_TOTAL.labels(status="success").inc()
        except Exception as exc:
            logger.error("chat_stream_persistence_failed", error=str(exc))
            yield f"event: error\ndata: {json.dumps({'detail': 'Could not save chat response'})}\n\n"
            CHAT_REQUESTS_TOTAL.labels(status="error").inc()
            return

        done_payload = {
            "session_id": str(session.id),
            "citations": [citation.model_dump(mode="json") for citation in citations],
            "latency_ms": {**latency, "llm_ms": round(llm_ms, 1)},
        }
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


async def _resolve_session(
    db: AsyncSession, session_id: uuid.UUID | None, owner_id: uuid.UUID
) -> ChatSession:
    if session_id is None:
        session = ChatSession(owner_id=owner_id)
        db.add(session)
        await db.commit()
        await db.refresh(session)
        return session
    return await _get_owned_session(db, session_id, owner_id)


async def _persist_turn(
    db: AsyncSession, session_id: uuid.UUID, question: str, answer: str, citations
) -> None:
    db.add(Message(session_id=session_id, role=MessageRole.USER, content=question))
    db.add(
        Message(
            session_id=session_id,
            role=MessageRole.ASSISTANT,
            content=answer,
            citations=[citation.model_dump(mode="json") for citation in citations],
        )
    )
    await db.commit()

    # Redis is an acceleration layer; failures must not undo durable DB writes.
    await append_turns(
        session_id,
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
    )
