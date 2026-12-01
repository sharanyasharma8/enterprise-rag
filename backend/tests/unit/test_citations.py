import json
import uuid

from app.chat.citations import build_context_block, extract_cited_sources
from app.retrieval.hybrid_retriever import RetrievedChunk


def _make_chunk(content="some content", page_number=1, filename="doc.pdf") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        page_number=page_number,
        section_title=None,
        filename=filename,
        doc_type="pdf",
        vector_rank=1,
        keyword_rank=None,
        fused_score=0.9,
    )


def test_extract_cited_sources_parses_markers_in_order():
    chunks = [_make_chunk("a"), _make_chunk("b"), _make_chunk("c")]
    answer = "Refunds take 5 days [2]. Also see policy [1][3]."

    citations = extract_cited_sources(answer, chunks)

    assert [c.chunk_id for c in citations] == [chunks[1].chunk_id, chunks[0].chunk_id, chunks[2].chunk_id]


def test_extract_cited_sources_deduplicates_repeated_markers():
    chunks = [_make_chunk("a"), _make_chunk("b")]
    answer = "Point one [1]. Point two [1]. Point three [2]."

    citations = extract_cited_sources(answer, chunks)

    assert len(citations) == 2
    assert citations[0].chunk_id == chunks[0].chunk_id
    assert citations[1].chunk_id == chunks[1].chunk_id


def test_extract_cited_sources_ignores_out_of_range_markers():
    chunks = [_make_chunk("a")]
    answer = "This references a source that doesn't exist [7]."

    citations = extract_cited_sources(answer, chunks)

    assert citations == []


def test_extract_cited_sources_truncates_long_snippets():
    long_content = "x" * 500
    chunks = [_make_chunk(long_content)]
    answer = "See detail [1]."

    citations = extract_cited_sources(answer, chunks)

    assert len(citations[0].snippet) < len(long_content)
    assert citations[0].snippet.endswith("...")


def test_build_context_block_numbers_sources_and_includes_location():
    chunks = [_make_chunk("first chunk", page_number=3, filename="handbook.pdf")]
    block = build_context_block(chunks)

    marker, source_json = block.split(" ", 1)
    source = json.loads(source_json)

    assert marker == "[1]"
    assert source == {
        "filename": "handbook.pdf",
        "location": "p.3",
        "text": "first chunk",
    }
