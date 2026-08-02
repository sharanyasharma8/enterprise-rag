"""
The generation stage of the RAG pipeline.

We use LangChain's `ChatOpenAI` for the LLM call (message formatting,
streaming, and provider abstraction), but retrieval is handled by our own
hybrid_retriever + reranker modules rather than a LangChain retriever --
this gives us full control over the RRF fusion and reranking logic while
still getting LangChain's prompt/streaming ergonomics for the generation
step itself.
"""
from collections.abc import AsyncIterator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.chat.citations import build_context_block
from app.config import get_settings
from app.retrieval.hybrid_retriever import RetrievedChunk

settings = get_settings()

SYSTEM_PROMPT = """You are an enterprise knowledge assistant. Answer the user's question using ONLY the \
numbered sources provided below. 

Rules:
- Every factual claim must be followed by a citation marker like [1] or [2] referencing the source number.
- If multiple sources support a claim, cite all of them, e.g. [1][3].
- If the sources do not contain enough information to answer, say so plainly instead of guessing.
- Be concise and directly answer the question first, then add supporting detail.
- Do not fabricate sources or citation numbers that were not provided.

Sources:
{context}
"""


def _get_llm(streaming: bool) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.OPENAI_CHAT_MODEL,
        temperature=settings.OPENAI_TEMPERATURE,
        api_key=settings.OPENAI_API_KEY,
        streaming=streaming,
    )


def _build_messages(history: list[dict], question: str, chunks: list[RetrievedChunk]) -> list:
    context = build_context_block(chunks) if chunks else "No sources were retrieved for this query."
    messages: list = [SystemMessage(content=SYSTEM_PROMPT.format(context=context))]

    for turn in history:
        if turn["role"] == "user":
            messages.append(HumanMessage(content=turn["content"]))
        elif turn["role"] == "assistant":
            messages.append(AIMessage(content=turn["content"]))

    messages.append(HumanMessage(content=question))
    return messages


async def generate_answer(history: list[dict], question: str, chunks: list[RetrievedChunk]) -> str:
    """Non-streaming generation, used by the JSON (non-SSE) chat endpoint and in tests."""
    llm = _get_llm(streaming=False)
    messages = _build_messages(history, question, chunks)
    result = await llm.ainvoke(messages)
    return result.content


async def stream_answer(history: list[dict], question: str, chunks: list[RetrievedChunk]) -> AsyncIterator[str]:
    """Token-by-token streaming generation, used by the SSE chat endpoint."""
    llm = _get_llm(streaming=True)
    messages = _build_messages(history, question, chunks)
    async for chunk in llm.astream(messages):
        if chunk.content:
            yield chunk.content
