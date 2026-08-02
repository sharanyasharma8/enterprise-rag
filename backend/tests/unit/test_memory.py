import uuid

import fakeredis.aioredis
import pytest

from app.chat import memory


@pytest.fixture(autouse=True)
def fake_redis(monkeypatch):
    fake = fakeredis.aioredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(memory, "_redis", fake)
    monkeypatch.setattr(memory, "get_redis", lambda: fake)
    yield fake


async def test_append_and_get_history_roundtrip():
    session_id = uuid.uuid4()
    await memory.append_turn(session_id, "user", "What is our PTO policy?")
    await memory.append_turn(session_id, "assistant", "You accrue 1.5 days per month.")

    history = await memory.get_history(session_id)

    assert history == [
        {"role": "user", "content": "What is our PTO policy?"},
        {"role": "assistant", "content": "You accrue 1.5 days per month."},
    ]


async def test_history_is_capped_to_max_turns(monkeypatch):
    monkeypatch.setattr(memory.settings, "MEMORY_MAX_TURNS", 3)
    session_id = uuid.uuid4()

    for i in range(5):
        await memory.append_turn(session_id, "user", f"message {i}")

    history = await memory.get_history(session_id)

    assert len(history) == 3
    # oldest messages are dropped, most recent are kept
    assert history[-1]["content"] == "message 4"


async def test_sessions_are_isolated():
    session_a = uuid.uuid4()
    session_b = uuid.uuid4()

    await memory.append_turn(session_a, "user", "session A message")
    await memory.append_turn(session_b, "user", "session B message")

    history_a = await memory.get_history(session_a)
    history_b = await memory.get_history(session_b)

    assert history_a[0]["content"] == "session A message"
    assert history_b[0]["content"] == "session B message"


async def test_clear_session_removes_history():
    session_id = uuid.uuid4()
    await memory.append_turn(session_id, "user", "hello")
    await memory.clear_session(session_id)

    history = await memory.get_history(session_id)
    assert history == []
