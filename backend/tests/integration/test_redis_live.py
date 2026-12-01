import os
import uuid

import pytest

from app.chat import memory


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_SERVICE_TESTS") != "1",
    reason="Requires live Redis/Valkey service; set RUN_LIVE_SERVICE_TESTS=1.",
)


@pytest.mark.asyncio
async def test_redis_memory_roundtrip_and_session_isolation():
    redis_client = memory.get_redis()
    await redis_client.ping()
    session_a = uuid.uuid4()
    session_b = uuid.uuid4()

    try:
        await memory.append_turns(
            session_a,
            [
                {"role": "user", "content": "What is the policy?"},
                {"role": "assistant", "content": "The limit is USD 65."},
            ],
        )
        await memory.append_turn(session_b, "user", "A separate session")

        history_a = await memory.get_history(session_a)
        history_b = await memory.get_history(session_b)

        assert [turn["role"] for turn in history_a] == ["user", "assistant"]
        assert history_a[1]["content"] == "The limit is USD 65."
        assert history_b == [{"role": "user", "content": "A separate session"}]
        assert await redis_client.ttl(memory._key(session_a)) > 0
    finally:
        await memory.clear_session(session_a)
        await memory.clear_session(session_b)
        await redis_client.aclose()
        memory._redis = None
