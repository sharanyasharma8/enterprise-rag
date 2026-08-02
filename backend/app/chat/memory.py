"""
Persistent, multi-session conversation memory backed by Redis.

Each chat session gets a Redis list at key `chat:memory:{session_id}` holding
JSON-encoded {"role", "content"} turns, capped to the most recent
MEMORY_MAX_TURNS and refreshed with a sliding TTL so idle sessions expire
automatically without needing a cleanup job. Postgres (`messages` table)
remains the permanent record; this is purely the "hot" cache used to build
the LLM prompt cheaply on every turn without hitting Postgres.
"""
import json
import uuid

import redis.asyncio as redis

from app.config import get_settings

settings = get_settings()
_redis: redis.Redis | None = None


def get_redis() -> redis.Redis:
    global _redis
    if _redis is None:
        _redis = redis.from_url(settings.REDIS_URL, decode_responses=True)
    return _redis


def _key(session_id: uuid.UUID) -> str:
    return f"chat:memory:{session_id}"


async def append_turn(session_id: uuid.UUID, role: str, content: str) -> None:
    r = get_redis()
    key = _key(session_id)
    payload = json.dumps({"role": role, "content": content})

    pipe = r.pipeline()
    pipe.rpush(key, payload)
    pipe.ltrim(key, -settings.MEMORY_MAX_TURNS, -1)
    pipe.expire(key, settings.MEMORY_TTL_SECONDS)
    await pipe.execute()


async def get_history(session_id: uuid.UUID) -> list[dict]:
    r = get_redis()
    raw = await r.lrange(_key(session_id), 0, -1)
    return [json.loads(item) for item in raw]


async def clear_session(session_id: uuid.UUID) -> None:
    r = get_redis()
    await r.delete(_key(session_id))
