from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from app.live.cache import CachedIndex, MemoryIndexCache
from app.live.contracts import (
    EventRef,
    IndexHit,
    IndexResult,
    Limits,
    LiveChunk,
    LiveEvent,
    ScopeVersion,
)
from app.live.storage import SqlEventStore, metadata
from tests.live.shared.fakes import AS_OF, DANMAKU, SCOPE, TRANSCRIPT, Clock

SOURCE = {
    "room_id": "42",
    "live_session_id": "501",
    "source_type": "danmaku",
    "event_id": "12",
    "revision": 1,
}
REF = EventRef(**SOURCE)
EVENT = LiveEvent(
    **SOURCE, start_ms=10, end_ms=12, text="Redis", received_at_utc=AS_OF, op="upsert"
)
CHUNK = LiveChunk(
    room_id="42",
    live_session_id="501",
    source_type="danmaku",
    chunk_id="12:0",
    chunk_revision=1,
    start_ms=10,
    end_ms=12,
    text="Redis",
    events=(REF,),
    rule_version="v1",
)
RESULT = IndexResult(
    items=(IndexHit(chunk=CHUNK, score=0.9, rank=1),),
    channels=("keyword", "dense"),
    fusion="server_rrf",
    status="ok",
)
VERSION = ScopeVersion(
    room_id="42",
    live_session_id="501",
    change_seq=7,
    indexed_through=7,
    content_version=7,
    index_version="idx-1",
    sealed=True,
)
LIMITS = Limits(sparse_k=50, dense_k=50, fusion_k=30, rerank_n=5)


@pytest.fixture
def wiring():
    clock = Clock()
    store = AsyncMock()
    store.version.return_value = VERSION
    store.verify.return_value = (EVENT,)
    index = AsyncMock()
    index.search.return_value = RESULT
    backend = MemoryIndexCache(clock=clock.monotonic)
    cached = CachedIndex(
        index, store, backend, cache_version="model-v1", index_version="idx-1", clock=clock.now
    )
    return cached, index, store, backend, clock


async def test_canonical_grants_and_verified_hit(wiring):
    cache, index, store, _, _ = wiring
    args = ((DANMAKU, TRANSCRIPT), "Redis", "hybrid", LIMITS)
    assert await cache.search(SCOPE, *args) == RESULT
    scope = SCOPE.model_copy(update={"ranges": tuple(reversed(SCOPE.ranges))})
    assert await cache.search(scope, tuple(reversed(args[0])), *args[1:]) == RESULT
    index.search.assert_awaited_once()
    assert store.verify.await_count == 2
    # Removal from raw evidence makes the cached result unusable even before version publication.
    store.verify.return_value = ()
    index.search.return_value = RESULT.model_copy(
        update={"status": "partial", "warnings": ("stale_evidence",)}
    )
    assert (await cache.search(SCOPE, *args)).status == "partial"
    assert index.search.await_count == 2


async def test_key_isolation_and_content_invalidation(wiring):
    cache, index, store, backend, clock = wiring
    await cache.search(SCOPE, (DANMAKU,), "Redis", "hybrid", LIMITS)
    for change in (
        {"principal_id": "18"},
        {"authz_version": "v2"},
        {"ranges": (DANMAKU.model_copy(update={"to_ms": 599999}),)},
    ):
        altered = SCOPE.model_copy(update=change)
        target = DANMAKU.model_copy(update={"to_ms": 590000}) if "ranges" in change else DANMAKU
        await cache.search(altered, (target,), "Redis", "hybrid", LIMITS)
    await cache.search(
        SCOPE, (DANMAKU,), "Redis", "hybrid", LIMITS.model_copy(update={"dense_k": 51})
    )
    await cache.search(SCOPE, (DANMAKU,), " redis ", "hybrid", LIMITS)
    other = CachedIndex(
        index, store, backend, cache_version="model-v2", index_version="idx-1", clock=clock.now
    )
    await other.search(SCOPE, (DANMAKU,), "Redis", "hybrid", LIMITS)
    assert index.search.await_count == 7
    store.version.return_value = VERSION.model_copy(
        update={"change_seq": 8, "content_version": 8, "indexed_through": 8}
    )
    await cache.search(SCOPE, (DANMAKU,), "Redis", "hybrid", LIMITS)
    assert index.search.await_count == 8
    clock.advance(60)
    with pytest.raises(PermissionError):
        await cache.search(SCOPE, (DANMAKU,), "Redis", "hybrid", LIMITS)
    assert index.search.await_count == 8


@pytest.mark.parametrize(
    "version",
    [
        {"sealed": False},
        {"indexed_through": 6},
        {"index_version": None},
        {"index_version": "idx-other"},
    ],
)
async def test_unreliable_snapshot_bypasses(wiring, version):
    cache, index, store, _, _ = wiring
    store.version.return_value = VERSION.model_copy(update=version)
    for _ in range(2):
        await cache.search(SCOPE, (DANMAKU,), "Redis", "hybrid", LIMITS)
    assert index.search.await_count == 2
    store.verify.assert_not_awaited()


async def test_cache_errors_and_corruption_bypass(wiring):
    cache, index, _, backend, _ = wiring
    backend.get = AsyncMock(side_effect=[b"{wrong", OSError("offline")])
    backend.set = AsyncMock(side_effect=OSError("offline"))
    for _ in range(2):
        assert await cache.search(SCOPE, (DANMAKU,), "Redis", "hybrid", LIMITS) == RESULT
    assert index.search.await_count == 2


@pytest.mark.parametrize("status", ["empty", "partial", "unavailable"])
async def test_nonfinal_or_empty_candidates_are_never_cached(wiring, status):
    cache, index, _, backend, _ = wiring
    backend.set = AsyncMock()
    index.search.return_value = RESULT.model_copy(update={"status": status, "items": ()})
    for _ in range(2):
        assert (await cache.search(SCOPE, (DANMAKU,), "Redis", "hybrid", LIMITS)).status == status
    assert index.search.await_count == 2
    backend.set.assert_not_awaited()


async def test_active_and_unauthorized_requests(wiring):
    cache, index, store, _, _ = wiring
    active = DANMAKU.model_copy(update={"ended_at_utc": None})
    for _ in range(2):
        await cache.search(SCOPE, (active,), "Redis", "hybrid", LIMITS)
    store.version.assert_not_awaited()
    outside = active.model_copy(update={"room_id": "43"})
    with pytest.raises(PermissionError):
        await cache.search(SCOPE, (outside,), "Redis", "hybrid", LIMITS)
    assert index.search.await_count == 2


async def test_new_change_during_cache_verification_forces_fresh_read(wiring):
    cache, index, store, _, _ = wiring
    args = (SCOPE, (DANMAKU,), "Redis", "hybrid", LIMITS)
    await cache.search(*args)
    changed = VERSION.model_copy(update={"change_seq": 8})
    store.version.side_effect = [VERSION, changed, changed]
    await cache.search(*args)
    assert index.search.await_count == 2


async def test_ttl_and_lru_capacity():
    clock = Clock()
    cache = MemoryIndexCache(ttl_seconds=1, max_entries=2, clock=clock.monotonic)
    await cache.set("a", b"1")
    await cache.set("b", b"2")
    assert await cache.get("a") == b"1"
    await cache.set("c", b"3")
    assert await cache.get("b") is None
    await cache.set("large", b"x" * (256 * 1024 + 1))
    assert await cache.get("large") is None
    clock.advance(1)
    assert await cache.get("a") is None and await cache.get("c") is None


async def test_real_store_does_not_infer_sealed_from_session_end(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path/'test.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(metadata.create_all)
        store = SqlEventStore(engine, clock=Clock().now)
        await store.append_page(DANMAKU, (EVENT,), "12", complete=True)
        await store.ack("index", DANMAKU, 1, 0)
        assert not (await store.version(DANMAKU)).sealed
        index = AsyncMock()
        index.search.return_value = RESULT
        cache = CachedIndex(
            index,
            store,
            MemoryIndexCache(),
            cache_version="model-v1",
            index_version="idx-1",
            clock=Clock().now,
        )
        for _ in range(2):
            assert await cache.search(SCOPE, (DANMAKU,), "Redis", "hybrid", LIMITS) == RESULT
        assert index.search.await_count == 2
    finally:
        await engine.dispose()


async def test_closed_coverage_and_generation_guard_runtime_cache(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path/'cache.db'}")
    clock = Clock()
    try:
        async with engine.begin() as conn:
            await conn.run_sync(metadata.create_all)
        store = SqlEventStore(engine, clock=clock.now, index_version="idx-1")
        index = AsyncMock()
        index.search.return_value = RESULT
        cache = CachedIndex(
            index,
            store,
            MemoryIndexCache(),
            cache_version="model-v1",
            index_version="idx-1",
            clock=clock.now,
            version_for_target=store.candidate_version,
        )
        args = (SCOPE, (DANMAKU,), "Redis", "hybrid", LIMITS)

        await store.append_page(DANMAKU, (EVENT,), "12")
        assert await store.ack("index", DANMAKU, 1, 0)
        for _ in range(2):
            await cache.search(*args)
        assert index.search.await_count == 2
        assert not (await store.candidate_version(TRANSCRIPT)).sealed

        await store.append_page(DANMAKU, (), "12", complete=True)
        for _ in range(2):
            await cache.search(*args)
        assert index.search.await_count == 3

        other = SqlEventStore(engine, clock=clock.now, index_version="idx-2")
        assert (await other.version(DANMAKU)).indexed_through == 0
        await store.append(EVENT.model_copy(update={"revision": 2, "op": "delete", "text": None}))
        await cache.search(*args)
        assert index.search.await_count == 4
    finally:
        await engine.dispose()
