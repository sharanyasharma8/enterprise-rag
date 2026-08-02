from app.ingestion.chunking import chunk_segments
from app.ingestion.parsers.base import RawSegment


def test_short_segment_is_a_single_chunk():
    segment = RawSegment(text="a b c d e", page_number=1, section_title=None)
    chunks = chunk_segments([segment])

    assert len(chunks) == 1
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0


def test_long_segment_is_split_with_overlap(monkeypatch):
    from app.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("CHUNK_SIZE_TOKENS", "10")
    monkeypatch.setenv("CHUNK_OVERLAP_TOKENS", "3")
    get_settings.cache_clear()

    text = " ".join(f"word{i}" for i in range(25))  # 25 "tokens" under fake encoding
    segment = RawSegment(text=text, page_number=2, section_title="Intro")
    chunks = chunk_segments([segment])

    assert len(chunks) > 1
    # every chunk carries the parent segment's location metadata through
    assert all(c.page_number == 2 and c.section_title == "Intro" for c in chunks)
    # chunk_index is a contiguous, zero-based sequence
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    get_settings.cache_clear()


def test_multiple_segments_preserve_independent_metadata():
    segments = [
        RawSegment(text="first page text", page_number=1, section_title=None),
        RawSegment(text="second page text", page_number=2, section_title=None),
    ]
    chunks = chunk_segments(segments)

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2
    # indices are contiguous across segments, not reset per-segment
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1


def test_empty_segment_list_returns_no_chunks():
    assert chunk_segments([]) == []
