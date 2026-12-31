from app.evaluation.experiment_matrix import (
    _validate_matrix,
    build_chunks,
    chunk_segment,
)
from app.ingestion.parsers.base import RawSegment


class FakeEncoding:
    def encode(self, text):
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)


def test_production_strategy_respects_token_size_and_overlap():
    encoding = FakeEncoding()
    segment = RawSegment(text="one two three four five six seven eight", page_number=2)

    chunks = chunk_segment(
        segment,
        strategy="production",
        size=4,
        overlap=1,
        encoding=encoding,
    )

    assert chunks == ["one two three four", "four five six seven", "seven eight"]


def test_sentence_strategy_keeps_sentence_units():
    encoding = FakeEncoding()
    segment = RawSegment(text="First statement. Second statement. Third statement.", page_number=1)

    chunks = chunk_segment(
        segment,
        strategy="sentence",
        size=2,
        overlap=0,
        encoding=encoding,
    )

    assert chunks == ["First statement.", "Second statement.", "Third statement."]


def test_paragraph_strategy_preserves_parser_segment_metadata():
    encoding = FakeEncoding()
    segment = RawSegment(
        text="First paragraph has words.\n\nSecond paragraph has more words.",
        page_number=4,
        section_title="Policy",
    )

    chunks = build_chunks(
        [("policy.pdf", [segment])],
        strategy="paragraph",
        size=5,
        overlap=0,
        encoding=encoding,
    )

    assert len(chunks) == 2
    assert all(item.filename == "policy.pdf" for item in chunks)
    assert all(item.page_number == 4 for item in chunks)
    assert all(item.section_title == "Policy" for item in chunks)


def test_matrix_rejects_overlap_larger_than_smallest_chunk():
    try:
        _validate_matrix({
            "embedding_models": ["text-embedding-3-small"],
            "chunk_sizes": [200, 400],
            "overlaps": [0, 250],
            "strategies": ["production"],
        })
    except ValueError as exc:
        assert "smaller" in str(exc)
    else:
        raise AssertionError("Invalid overlap was accepted")


def test_matrix_requires_known_strategies():
    try:
        _validate_matrix({
            "embedding_models": ["text-embedding-3-small"],
            "chunk_sizes": [400],
            "overlaps": [60],
            "strategies": ["random"],
        })
    except ValueError as exc:
        assert "strategies" in str(exc)
    else:
        raise AssertionError("Unknown chunking strategy was accepted")
