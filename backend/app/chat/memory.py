"""
Persistent conversation memory with Redis as a best-effort hot cache.

Postgres remains the source of truth. When Redis is empty or unavailable,
history is reconstructed from the durable Message rows and the cache is
repopulated when Redis is reachable.
"""

import json
import uuid

import redis.asyncio as redis
from redis.exceptions import RedisError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models.models import Message

settings = get_settings()
_redis: redis.Redis | None = None


def get_redis() -> redis.Redis | None:
    global _redis
    if not settings.REDIS_ENABLED:
        return None
    if _redis is None:
        _redis = redis.from_url(settings.REDIS_URL, decode_responses=True)
    return _redis


def _key(session_id: uuid.UUID) -> str:
    return f"chat:memory:{session_id}"


async def append_turn(session_id: uuid.UUID, role: str, content: str) -> None:
    """Append one turn to the cache without making Redis a point of failure."""
    await append_turns(session_id, [{"role": role, "content": content}])


async def append_turns(session_id: uuid.UUID, turns: list[dict]) -> None:
    """Atomically append a complete turn batch so the cache cannot split a pair."""
    if not turns or not settings.REDIS_ENABLED:
        return
    try:
        client = get_redis()
        key = _key(session_id)
        pipe = client.pipeline(transaction=True)
        pipe.rpush(key, *(json.dumps(turn) for turn in turns))
        pipe.ltrim(key, -settings.MEMORY_MAX_TURNS, -1)
        pipe.expire(key, settings.MEMORY_TTL_SECONDS)
        await pipe.execute()
    except RedisError:
        # The durable chat turn has already been committed to Postgres.
        return


async def get_history(
    session_id: uuid.UUID, db: AsyncSession | None = None
) -> list[dict]:
    """Read hot history, falling back to Postgres when cache is empty or offline."""
    cached_history: list[dict] = []
    if settings.REDIS_ENABLED:
        try:
            raw = await get_redis().lrange(_key(session_id), 0, -1)
            cached_history = [json.loads(item) for item in raw]
        except (RedisError, json.JSONDecodeError, TypeError):
            cached_history = []

    if cached_history:
        return cached_history

    if db is None:
        return []

    result = await db.execute(
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at.desc())
        .limit(settings.MEMORY_MAX_TURNS)
    )
    messages = list(reversed(result.scalars().all()))
    history = [{"role": message.role.value, "content": message.content} for message in messages]

    if history and settings.REDIS_ENABLED:
        try:
            client = get_redis()
            key = _key(session_id)
            pipe = client.pipeline()
            pipe.delete(key)
            pipe.rpush(key, *(json.dumps(turn) for turn in history))
            pipe.expire(key, settings.MEMORY_TTL_SECONDS)
            await pipe.execute()
        except RedisError:
            pass

    return history


async def clear_session(session_id: uuid.UUID) -> None:
    if not settings.REDIS_ENABLED:
        return
    try:
        await get_redis().delete(_key(session_id))
    except RedisError:
        return


async def close_redis_client() -> None:
    """Close the cached Redis connection pool during API shutdown."""
    global _redis
    if _redis is not None:
        await _redis.aclose()
        _redis = None
