"""
Shared test fixtures.

Two testing tiers are used across this suite (see README Testing section):

- tests/unit: pure logic, fully mocked/offline. No network, no Docker
  required. This is what CI runs on every PR.
- tests/integration: exercises real Postgres/Redis/Qdrant via docker-compose
  and a real (or recorded) OpenAI call. Skipped automatically if
  RUN_INTEGRATION_TESTS=1 is not set, since they require the full stack to be
  up.
"""
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("OPENAI_API_KEY", "sk-test-key-not-real")
os.environ.setdefault("JWT_SECRET_KEY", "test-secret")
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("REDIS_HOST", "localhost")
os.environ.setdefault("QDRANT_HOST", "localhost")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _FakeEncoding:
    """
    A deterministic, dependency-free stand-in for tiktoken's cl100k_base
    encoding. Real token counts differ slightly, but the chunker's *behavior*
    (splitting at `size` tokens with `overlap` tokens of context repeated)
    is fully exercised by whitespace tokenization -- which is all these tests
    check. This lets chunking tests run with zero network access.
    """

    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))

    def decode(self, tokens: list[int]) -> str:
        return " ".join(str(t) for t in tokens)


@pytest.fixture(autouse=True)
def fake_tiktoken_encoding(monkeypatch):
    from app.ingestion import chunking

    monkeypatch.setattr(chunking, "_get_encoding", lambda: _FakeEncoding())
    yield


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent / "fixtures"
