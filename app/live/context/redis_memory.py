"""Redis-backed short-term conversation history."""

import logging
from collections.abc import Awaitable
from hashlib import sha256
from typing import cast

from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from .memory import MAX_AGE, MAX_TURNS, ConversationKey, ConversationTurn

logger = logging.getLogger(__name__)


class RedisConversationStore:
    def __init__(self, redis: Redis) -> None:
        self.redis = redis

    @staticmethod
    def _key(key: ConversationKey) -> str:
        digest = sha256(key.model_dump_json().encode()).hexdigest()
        return f"live:conversation:v1:{digest}"

    async def recent(self, key: ConversationKey) -> tuple[ConversationTurn, ...]:
        try:
            rows = await cast(
                Awaitable[list[str | bytes]], self.redis.lrange(self._key(key), -MAX_TURNS, -1)
            )
            return tuple(ConversationTurn.model_validate_json(row) for row in rows)
        except (RedisError, ValidationError):
            logger.warning("live_memory_read_unavailable")
            return ()

    async def append(self, turn: ConversationTurn) -> None:
        key = self._key(turn.key)
        try:
            async with self.redis.pipeline(transaction=True) as pipe:
                pipe.rpush(key, turn.model_dump_json())
                pipe.ltrim(key, -MAX_TURNS, -1)
                pipe.expire(key, int(MAX_AGE.total_seconds()))
                await pipe.execute()
        except RedisError:
            logger.warning("live_memory_write_unavailable")
