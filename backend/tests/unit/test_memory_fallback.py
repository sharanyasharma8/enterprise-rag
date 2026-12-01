from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from redis.exceptions import ConnectionError

from app.chat import memory
from app.models.models import MessageRole


@pytest.mark.asyncio
async def test_memory_falls_back_to_postgres_when_redis_is_unavailable(monkeypatch):
    async def unavailable_redis():
        raise ConnectionError("redis unavailable")

    monkeypatch.setattr(memory, "get_redis", unavailable_redis)
    rows = [
        SimpleNamespace(role=MessageRole.ASSISTANT, content="The answer is 42."),
        SimpleNamespace(role=MessageRole.USER, content="What is the answer?"),
    ]
    result = SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: rows))
    db = SimpleNamespace(execute=AsyncMock(return_value=result))

    history = await memory.get_history(__import__("uuid").uuid4(), db)

    assert history == [
        {"role": "user", "content": "What is the answer?"},
        {"role": "assistant", "content": "The answer is 42."},
    ]
