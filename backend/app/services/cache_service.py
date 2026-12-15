"""
Cache Service — Redis with in-memory fallback
"""
import json
import hashlib
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class CacheService:
    def __init__(self):
        self._redis = None
        self._memory: dict = {}
        self._initialized = False

    async def _init(self):
        if self._initialized:
            return
        try:
            import redis.asyncio as aioredis
            self._redis = aioredis.from_url("redis://localhost:6379", decode_responses=True)
            await self._redis.ping()
            logger.info("CacheService: connected to Redis")
        except Exception:
            try:
                import fakeredis.aioredis as fakeredis
                self._redis = fakeredis.FakeRedis()
                logger.info("CacheService: using fakeredis (in-memory)")
            except ImportError:
                logger.info("CacheService: using plain dict cache")
                self._redis = None
        self._initialized = True

    def _make_key(self, prefix: str, **kwargs) -> str:
        raw = json.dumps(kwargs, sort_keys=True, ensure_ascii=False)
        digest = hashlib.md5(raw.encode()).hexdigest()[:16]
        return f"research_x:{prefix}:{digest}"

    async def get(self, key: str) -> Optional[Any]:
        await self._init()
        try:
            if self._redis:
                value = await self._redis.get(key)
                return json.loads(value) if value else None
            return self._memory.get(key)
        except Exception as e:
            logger.warning(f"Cache GET failed: {e}")
        return None

    async def set(self, key: str, value: Any, ttl: int = 3600) -> bool:
        await self._init()
        try:
            serialized = json.dumps(value, ensure_ascii=False)
            if self._redis:
                await self._redis.set(key, serialized, ex=ttl)
            else:
                self._memory[key] = json.loads(serialized)
            return True
        except Exception as e:
            logger.warning(f"Cache SET failed: {e}")
            return False

    async def invalidate(self, key: str) -> bool:
        await self._init()
        try:
            if self._redis:
                await self._redis.delete(key)
            else:
                self._memory.pop(key, None)
            return True
        except Exception as e:
            logger.warning(f"Cache INVALIDATE failed: {e}")
            return False

    def make_search_key(
        self,
        query: str,
        language: str,
        offset: int,
        limit: int,
        lambda_param: float,
    ) -> str:
        """Cache key for a search response.

        lambda_param is part of the key: it changes the ranking, so a request
        with a different relevance/diversity balance must not be served the
        response cached for another weight.
        """
        return self._make_key(
            "search",
            query=query,
            language=language,
            offset=offset,
            limit=limit,
            lambda_param=round(float(lambda_param), 4),
        )

    def make_translation_key(self, url: str, language: str) -> str:
        return self._make_key("translate", url=url, language=language)


cache_service = CacheService()
