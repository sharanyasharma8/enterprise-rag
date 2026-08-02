"""
Format-aware chunking.

Rather than a single "split every N characters" strategy, we chunk within the
boundaries the parser already gave us (page / slide / section / sheet range).
This keeps citations precise -- a chunk never spans two PDF pages or two
slides -- while still applying a consistent token-based window *within* each
segment so very long pages/sections don't produce oversized chunks and very
short ones aren't split unnecessarily.
"""
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from app.config import get_settings
from app.ingestion.parsers.base import RawSegment


@lru_cache(maxsize=1)
def _get_encoding():
    # Lazily loaded (and cached) rather than at import time: tiktoken fetches
    # the BPE merge file from a remote blob on first use, so doing this
    # eagerly at import time would make the whole app fail to start in an
    # air-gapped environment even if chunking is never called. Loading it
    # lazily also makes this trivial to monkeypatch in unit tests.
    return tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    content: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    token_count: int


def _split_tokens(text: str, size: int, overlap: int) -> list[str]:
    encoding = _get_encoding()
    tokens = encoding.encode(text)
    if len(tokens) <= size:
        return [text]

    pieces = []
    start = 0
    while start < len(tokens):
        end = min(start + size, len(tokens))
        pieces.append(encoding.decode(tokens[start:end]))
        if end == len(tokens):
            break
        start = end - overlap  # overlap keeps context continuity across chunk boundaries
    return pieces


def chunk_segments(segments: list[RawSegment]) -> list[Chunk]:
    settings = get_settings()
    encoding = _get_encoding()
    chunks: list[Chunk] = []
    idx = 0

    for segment in segments:
        pieces = _split_tokens(segment.text, settings.CHUNK_SIZE_TOKENS, settings.CHUNK_OVERLAP_TOKENS)
        for piece in pieces:
            chunks.append(
                Chunk(
                    content=piece,
                    chunk_index=idx,
                    page_number=segment.page_number,
                    section_title=segment.section_title,
                    token_count=len(encoding.encode(piece)),
                )
            )
            idx += 1

    return chunks
