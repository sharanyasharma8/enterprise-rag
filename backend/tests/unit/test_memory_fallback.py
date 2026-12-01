import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from redis.exceptions import ConnectionError

from app.chat import memory
from app.models.models import MessageRole


@pytest.mark.asyncio
async def test_memory_falls_back_to_postgres_when_redis_is_unavailable(monkeypatch):
    def unavailable_redis():
        raise ConnectionError("redis unavailable")

    monkeypatch.setattr(memory, "get_redis", unavailable_redis)
    rows = [
        SimpleNamespace(role=MessageRole.ASSISTANT, content="The answer is 42."),
        SimpleNamespace(role=MessageRole.USER, content="What is the answer?"),
    ]
    result = SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: rows))
    db = SimpleNamespace(execute=AsyncMock(return_value=result))

    history = await memory.get_history(uuid.uuid4(), db)

    assert history == [
        {"role": "user", "content": "What is the answer?"},
        {"role": "assistant", "content": "The answer is 42."},
    ]


@pytest.mark.asyncio
async def test_memory_skips_redis_entirely_when_demo_disables_it(monkeypatch):
    monkeypatch.setattr(memory.settings, "REDIS_ENABLED", False)

    def redis_must_not_be_called():
        raise AssertionError("Redis should be disabled in the free demo")

    monkeypatch.setattr(memory, "get_redis", redis_must_not_be_called)
    rows = [
        SimpleNamespace(role=MessageRole.ASSISTANT, content="Answer from Postgres."),
        SimpleNamespace(role=MessageRole.USER, content="Question from Postgres?"),
    ]
    result = SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: rows))
    db = SimpleNamespace(execute=AsyncMock(return_value=result))

    history = await memory.get_history(uuid.uuid4(), db)

    assert history == [
        {"role": "user", "content": "Question from Postgres?"},
        {"role": "assistant", "content": "Answer from Postgres."},
    ]
