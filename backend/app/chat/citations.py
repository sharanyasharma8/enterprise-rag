import json
import re

from app.retrieval.hybrid_retriever import RetrievedChunk
from app.schemas.schemas import Citation

_CITATION_MARKER_RE = re.compile(r"\[(\d+)\]")
_SNIPPET_LEN = 220


def build_context_block(chunks: list[RetrievedChunk]) -> str:
    """Encode each excerpt as JSON so untrusted document text stays delimited."""
    lines = []
    for index, chunk in enumerate(chunks, start=1):
        location = f"p.{chunk.page_number}" if chunk.page_number else (chunk.section_title or "")
        source = {
            "filename": chunk.filename,
            "location": location,
            "text": chunk.content,
        }
        lines.append(f"[{index}] {json.dumps(source, ensure_ascii=False)}")
    return "\n\n".join(lines)


def extract_cited_sources(answer_text: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    """Map valid [n] markers to unique source chunks, in first-use order."""
    seen: list[int] = []
    for match in _CITATION_MARKER_RE.finditer(answer_text):
        number = int(match.group(1))
        if 1 <= number <= len(chunks) and number not in seen:
            seen.append(number)

    citations = []
    for number in seen:
        chunk = chunks[number - 1]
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
