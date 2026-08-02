import re

from app.retrieval.hybrid_retriever import RetrievedChunk
from app.schemas.schemas import Citation

_CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")

_SNIPPET_LEN = 220


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """
    Render retrieved chunks as a numbered source list for the prompt. The LLM
    is instructed (see rag_chain.SYSTEM_PROMPT) to cite using these same
    numbers, e.g. "Refunds are processed within 5 days [2]." -- which is what
    lets us map inline citations back to concrete document/page references.
    """
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        location = f"p.{chunk.page_number}" if chunk.page_number else (chunk.section_title or "")
        lines.append(f"[{i}] Source: {chunk.filename} ({location})\n{chunk.content}")
    return "\n\n".join(lines)


def extract_cited_sources(answer_text: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    """Parse [n] markers actually used in the generated answer and map them
    back to the concrete chunk they refer to, deduplicated, in first-use order."""
    seen: list[int] = []
    for match in _CITATION_MARKER_RE.finditer(answer_text):
        n = int(match.group(1))
        if 1 <= n <= len(chunks) and n not in seen:
            seen.append(n)

    citations = []
    for n in seen:
        chunk = chunks[n - 1]
        snippet = chunk.content[:_SNIPPET_LEN].strip()
        if len(chunk.content) > _SNIPPET_LEN:
            snippet += "..."
        citations.append(
            Citation(
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                filename=chunk.filename,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                snippet=snippet,
                score=chunk.fused_score,
            )
        )
    return citations
