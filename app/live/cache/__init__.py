"""Opt-in process-local cache for versioned, sealed live index candidates."""

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from datetime import datetime

from app.core.time import utcnow
from app.live.context import contains_target
from app.live.contracts import (
    AccessScope,
    ChunkRef,
    EventRef,
    EventStore,
    Index,
    IndexResult,
    Limits,
    LiveChunk,
    Mode,
    ScopeVersion,
    Target,
)

_MAX_ENTRY_BYTES = 256 * 1024


class MemoryIndexCache:
    """Bound storage by TTL, entry count and encoded entry size."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 60,
        max_entries: int = 128,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds <= 0 or max_entries < 1:
            raise ValueError("cache limits must be positive")
        self._clock = clock
        self._ttl = ttl_seconds
        self._limit = max_entries
        self._entries: OrderedDict[str, tuple[float, bytes]] = OrderedDict()

    async def get(self, key: str) -> bytes | None:
        row = self._entries.pop(key, None)
        if row is None or row[0] <= self._clock():
            return None
        self._entries[key] = row
        return row[1]

    async def set(self, key: str, value: bytes) -> None:
        if len(value) > _MAX_ENTRY_BYTES:
            return
        self._entries.pop(key, None)
        self._entries[key] = (self._clock() + self._ttl, value)
        while len(self._entries) > self._limit:
            self._entries.popitem(last=False)


def _key(
    scope: AccessScope,
    targets: tuple[Target, ...],
    grants: tuple[Target, ...],
    query: str,
    mode: Mode,
    limits: Limits,
    versions: tuple[ScopeVersion, ...],
    cache_version: str,
) -> str:
    identity = (
        "live-index-candidates-v1",
        cache_version,
        scope.principal_id,
        scope.authz_version,
        sorted({t.model_dump_json() for t in targets}),
        sorted({g.model_dump_json() for g in grants}),
        query,
        mode,
        limits.model_dump(mode="json"),
        sorted(v.model_dump_json() for v in versions),
    )
    return hashlib.sha256(
        json.dumps(identity, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


class CachedIndex:
    """Cache candidates before reranking. Requires trusted projection and index versions.

    cache_version identifies the model, tokenizer, fusion and chunking settings.
    Use the original index for writes; its generation must equal index_version.
    """

    def __init__(
        self,
        index: Index,
        store: EventStore,
        backend: MemoryIndexCache,
        *,
        cache_version: str,
        index_version: str,
        clock: Callable[[], datetime] = utcnow,
        version_for_target: Callable[[Target], Awaitable[ScopeVersion]] | None = None,
    ) -> None:
        if not cache_version.strip() or not index_version.strip():
            raise ValueError("cache and index versions are required")
        self._index = index
        self._store = store
        self._cache = backend
        self._cache_version = cache_version
        self._index_version = index_version
        self._clock = clock
        self._version_for_target = version_for_target

    async def upsert(self, chunk: LiveChunk, vector: tuple[float, ...], index_version: str) -> None:
        await self._index.upsert(chunk, vector, index_version)

    async def retire(self, chunk: ChunkRef, index_version: str) -> None:
        await self._index.retire(chunk, index_version)

    async def _versions(self, targets: tuple[Target, ...]) -> tuple[ScopeVersion, ...]:
        read = self._version_for_target or self._store.version
        return tuple([await read(target) for target in targets])

    async def _verified(
        self,
        scope: AccessScope,
        filters: tuple[Target, ...],
        result: IndexResult,
        mode: Mode,
    ) -> bool:
        channels = {"keyword": ("keyword",), "dense": ("dense",), "hybrid": ("keyword", "dense")}
        if (
            result.status != "ok"
            or not result.items
            or result.warnings
            or result.channels != channels[mode]
            or result.fusion != ("server_rrf" if mode == "hybrid" else "none")
        ):
            return False
        refs = tuple(dict.fromkeys(ref for item in result.items for ref in item.chunk.events))
        events = await self._store.verify(scope, refs)
        by_ref = {
            EventRef(**event.model_dump(include=set(EventRef.model_fields))): event
            for event in events
            if event.op == "upsert"
        }
        for hit in result.items:
            chunk = hit.chunk
            source = (chunk.room_id, chunk.live_session_id, chunk.source_type)
            if not any(
                source == (t.room_id, t.live_session_id, t.source_type)
                and t.from_ms < chunk.end_ms
                and chunk.start_ms < t.to_ms
                and any(
                    contains_target(g, t)
                    and g.from_ms <= chunk.start_ms
                    and chunk.end_ms <= g.to_ms
                    for g in scope.ranges
                )
                for t in filters
            ):
                return False
            if any(
                (r.room_id, r.live_session_id, r.source_type) != source
                or (event := by_ref.get(r)) is None
                or not chunk.start_ms <= event.start_ms < event.end_ms <= chunk.end_ms
                for r in chunk.events
            ):
                return False
        return True

    async def search(
        self,
        scope: AccessScope,
        filters: tuple[Target, ...],
        query: str,
        mode: Mode,
        limits: Limits,
    ) -> IndexResult:
        now = self._clock()
        groups = tuple(tuple(g for g in scope.ranges if contains_target(g, t)) for t in filters)
        if now >= scope.expires_at_utc or not groups or not all(groups):
            raise PermissionError("ungranted index range")
        if any(t.ended_at_utc is None or t.ended_at_utc > now for t in filters):
            return await self._index.search(scope, filters, query, mode, limits)

        targets = tuple(dict.fromkeys(filters))
        cache_key = None
        try:
            versions = await self._versions(targets)
            if all(
                v.room_id == s.room_id
                and v.live_session_id == s.live_session_id
                and v.sealed
                and v.change_seq == v.indexed_through
                and v.index_version == self._index_version
                for s, v in zip(targets, versions, strict=True)
            ):
                grants = tuple(g for group in groups for g in group)
                cache_key = _key(
                    scope, filters, grants, query, mode, limits, versions, self._cache_version
                )
                raw = await self._cache.get(cache_key)
                if raw is not None:
                    cached = IndexResult.model_validate_json(raw)
                    if (
                        await self._verified(scope, filters, cached, mode)
                        and await self._versions(targets) == versions
                    ):
                        if self._clock() >= scope.expires_at_utc:
                            raise PermissionError("expired index scope")
                        return cached
        except PermissionError:
            raise
        except Exception:
            # Cache access or verification failure leaves the primary index available.
            pass
        result = await self._index.search(scope, filters, query, mode, limits)
        if cache_key is not None:
            try:
                if (
                    await self._verified(scope, filters, result, mode)
                    and await self._versions(targets) == versions
                ):
                    if self._clock() < scope.expires_at_utc:
                        await self._cache.set(cache_key, result.model_dump_json().encode())
            except Exception:
                pass
        return result
