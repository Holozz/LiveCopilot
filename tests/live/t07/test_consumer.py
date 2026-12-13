import asyncio
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.exceptions import LLMProviderError
from app.live.contracts import LiveEvent
from app.live.indexing import IndexConsumer, chunks_for
from app.live.storage import SqlEventStore, metadata
from app.providers.embeddings import HashEmbeddingProvider
from tests.live.shared.fakes import AS_OF, DANMAKU as SESSION, SCOPE, Clock


def event(key="a", rev=1, start=1, text="same", source="danmaku"):
    return LiveEvent(
        room_id=SESSION.room_id,
        live_session_id=SESSION.live_session_id,
        source_type=source,
        event_id=key,
        revision=rev,
        start_ms=start,
        end_ms=start + 1,
        text=text,
        op="upsert" if text else "delete",
        received_at_utc=AS_OF,
    )


class Encoder:
    dim = 2
    model = "bge"
    backend = "local"

    def __init__(self):
        self.calls = []

    async def embed(self, texts):
        self.calls.append(texts)
        return [[1.0, 2.0] for _ in texts]


class Points:
    def __init__(self):
        self.points = {}

    def key(self, item):
        return (
            item.room_id,
            item.live_session_id,
            item.source_type,
            item.chunk_id,
            item.chunk_revision,
        )

    async def upsert(self, chunk, vector, index_version):
        assert vector == (1.0, 2.0) and index_version == "v1"
        self.points[self.key(chunk)] = chunk

    async def retire(self, ref, index_version):
        assert index_version == "v1"
        self.points.pop(self.key(ref), None)


@pytest.fixture
async def store(tmp_path):
    db = create_async_engine(f"sqlite+aiosqlite:///{tmp_path/'data.db'}")
    try:
        async with db.begin() as conn:
            await conn.run_sync(metadata.create_all)
        yield SqlEventStore(db, clock=Clock().now)
    finally:
        await db.dispose()


def worker(store, points, **options):
    return IndexConsumer(store, points, Encoder(), model="bge", index_version="v1", **options)


async def test_rechunk_move_and_delete(store):
    index = Points()
    job = worker(store, index, batch_size=2)
    first = event(text="转" * 800)
    await store.append(first)
    assert await job.run_once(SESSION) == 1
    assert list(index.points.values()) == list(chunks_for(first))
    assert [len(c) for c in job.embedding.calls] == [2, 1]
    moved = event(rev=2, start=500000)
    transcript = event(source="transcript")
    for e in (moved, transcript):
        await store.append(e)
    assert await job.backlog(SESSION) == 2
    assert await job.run_once(SESSION) == 3
    assert set(index.points.values()) == set(chunks_for(moved) + chunks_for(transcript))
    assert (await store.append(first))[0] == "stale"
    await store.append(event(rev=3, text=None))
    assert await job.run_once(SESSION) == 4
    assert tuple(index.points.values()) == chunks_for(transcript)
    assert await job.run_once(SESSION) == 4
    assert await job.backlog(SESSION) == 0


async def test_crash_before_ack_and_restart_with_larger_batch(store, monkeypatch):
    points = Points()
    first = event()
    await store.append(first)
    with monkeypatch.context() as patch:
        patch.setattr(store, "ack", AsyncMock(side_effect=asyncio.CancelledError))
        with pytest.raises(asyncio.CancelledError):
            await worker(store, points).run_once(SESSION)
    assert tuple(points.points.values()) == chunks_for(first)
    assert (await store.version(SESSION)).indexed_through == 0
    await store.append(event(rev=2, text="broken"))
    last = event(rev=3, text="fixed")
    await store.append(last)
    assert await worker(store, points).run_once(SESSION) == 3
    assert tuple(points.points.values()) == chunks_for(last)


async def test_partial_failure_blocks_ack_but_not_sql(store, monkeypatch):
    points = Points()
    job = worker(store, points, retries=1)
    for key in ("a", "b", "c"):
        await store.append(event(key))
    write = points.upsert

    async def fail_second(chunk, *args):
        if chunk.events[0].event_id == "b":
            raise TimeoutError()
        await write(chunk, *args)

    with monkeypatch.context() as patch:
        patch.setattr(points, "upsert", fail_second)
        patch.setattr("app.core.retry._full_jitter_delay", lambda *args: 0)
        with pytest.raises(LLMProviderError):
            await job.run_once(SESSION)
    assert len(job.embedding.calls) == 2
    assert len(points.points) == 1 and await job.backlog(SESSION) == 3
    assert len((await store.range(SCOPE, SESSION, None, 10)).items) == 3
    assert await job.run_once(SESSION) == 3
    assert len(points.points) == 3


async def test_cleanup_failure_stalls_until_replayed(store, monkeypatch):
    points = Points()
    job = worker(store, points)
    await store.append(event(text="长" * 800))
    assert await job.run_once(SESSION) == 1
    moved = event(rev=2, start=400)
    await store.append(moved)
    with monkeypatch.context() as patch:
        patch.setattr(points, "retire", AsyncMock(side_effect=RuntimeError("not confirmed")))
        with pytest.raises(RuntimeError, match="not confirmed"):
            await job.run_once(SESSION)
    assert await job.backlog(SESSION) == 1
    assert len(points.points) == 4
    assert await job.run_once(SESSION) == 2
    assert tuple(points.points.values()) == chunks_for(moved)


async def test_losing_writer_removes_resurrected_points(store):
    points = Points()
    entered = asyncio.Event()
    release = asyncio.Event()
    write = points.upsert

    async def pause_first(chunk, *args):
        if chunk.chunk_revision == 1:
            entered.set()
            await release.wait()
        await write(chunk, *args)

    points.upsert = pause_first
    await store.append(event())
    slow = asyncio.create_task(worker(store, points).run_once(SESSION))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        revised = event(rev=2, text="changed")
        await store.append(revised)
        assert await worker(store, points).run_once(SESSION) == 2
    finally:
        release.set()
        await asyncio.wait_for(slow, 2)
    assert slow.result() == 2
    assert tuple(points.points.values()) == chunks_for(revised)


async def test_consumer_rejects_gaps_and_forged_batches(store):
    points = Points()
    job = worker(store, points)
    for key in ("a", "b"):
        await store.append(event(key))
    changes = await store.changes("index", SESSION, 0, 10)
    version = await store.version(SESSION)
    for bad in (
        changes[1:],
        changes[::-1],
        (changes[0].model_copy(update={"event": event("fake")}),),
    ):
        with pytest.raises(ValueError):
            await job.process(bad, version, 0)
    assert not points.points
    assert await job.process(changes, version, 0) == 2
    assert await job.process(changes, version, 0) == 2
    assert len(job.embedding.calls) == 1 and len(points.points) == 2


@pytest.mark.parametrize("failure", ["dim", "hash", "model", "nan", "partial"])
async def test_embedding_contract(store, failure):
    points = Points()
    job = worker(store, points)
    await store.append(event())

    async def changed(texts):
        if failure == "dim":
            job.embedding.dim = 3
        if failure == "hash":
            job.embedding.backend = "hash"
        if failure == "model":
            job.embedding.model = "other"
        if failure == "partial":
            return []
        return [[float("nan") if failure == "nan" else 1.0, 2.0]]

    job.embedding.embed = changed
    with pytest.raises(ValueError):
        await job.run_once(SESSION)
    assert await job.backlog(SESSION) == 1 and not points.points
    with pytest.raises(ValueError):
        IndexConsumer(store, points, HashEmbeddingProvider(), model="bge", index_version="v1")
