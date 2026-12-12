import asyncio
from datetime import timedelta

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from app.live.contracts import Analysis, Coverage, EventRef, LiveEvent, Summary, Window
from app.live.storage import SqlEventStore, metadata
from tests.live.shared.fakes import AS_OF, DANMAKU as T, SCOPE, Clock

KEY = dict(room_id=T.room_id, live_session_id=T.live_session_id, source_type=T.source_type)


def event(key="a", at=100, rev=1, text="same"):
    return LiveEvent(
        **KEY,
        event_id=key,
        start_ms=at,
        end_ms=at + 10,
        revision=rev,
        text=text,
        op="upsert" if text else "delete",
        received_at_utc=AS_OF,
    )


@pytest.fixture
async def store(tmp_path):
    db = create_async_engine(f"sqlite+aiosqlite:///{tmp_path/'events.db'}")
    async with db.begin() as c:
        await c.run_sync(metadata.create_all)
    try:
        yield SqlEventStore(db, clock=Clock().now)
    finally:
        await db.dispose()


async def test_races_and_replay(store):
    a = event()
    assert (
        sorted(await asyncio.gather(*[store.append(a) for _ in range(5)]))
        == [("applied", 1)] + [("duplicate", 1)] * 4
    )
    assert await store.append(event(text="other")) == ("conflict", 1)
    assert await store.append(
        a.model_copy(update=dict(received_at_utc=AS_OF + timedelta(seconds=1)))
    ) == ("duplicate", 1)
    moved = event(at=90, rev=2)
    assert await store.append(moved) == ("applied", 2)
    assert await store.append(event(at=90, rev=3, text=None)) == ("applied", 3)
    assert await store.append(a) == ("stale", 3)
    assert not await store.verify(SCOPE, (a, moved))
    changes = await store.changes("index", T, 1, 2)
    assert changes[0].previous == a and changes[0].event == moved
    assert changes[1].previous == moved
    assert not await store.ack("index", T, 4, 0)
    assert sorted(await asyncio.gather(*[store.ack("index", T, 2, 0) for _ in range(2)])) == [
        False,
        True,
    ]
    assert await store.progress("window", T) == 0
    assert await store.ack("index", T, 3, 2)
    assert (await store.version(T)).indexed_through == 3


async def test_page_restart_and_conflict(store):
    a, b = event(), event("b")
    await store.append_page(T, (a,), "15")
    with pytest.raises(ValueError):
        await store.append_page(T, (b, event(text="bad")), "18")
    other = SqlEventStore(store.engine, clock=Clock().now)
    assert await other.source_cursor(T) == "15"
    assert not await other.verify(SCOPE, (b,))
    await other.append_page(T, (b,), "12", complete=True)
    assert await store.source_cursor(T) == "15"
    first = await store.range(SCOPE, T, None, 1)
    assert first.items == (a,) and first.next_cursor and not first.coverage.missing
    assert (await store.range(SCOPE, T, first.next_cursor, 1)).items == (b,)
    await store.append(event("c", 50))
    with pytest.raises(ValueError):
        await store.range(SCOPE, T, first.next_cursor, 1)
    assert await store.neighbors(SCOPE, T, a, 1) == (event("c", 50), b)


async def test_edges(store):
    a = event()
    await store.append(a)
    query = T.model_copy(update=dict(from_ms=105))
    assert (await store.range(SCOPE, query, None, 10)).items == (a,)
    edge = SCOPE.model_copy(update=dict(ranges=(query,)))
    assert not (await store.range(edge, query, None, 10)).items
    assert not await store.verify(edge, (a,))
    with pytest.raises(PermissionError):
        await store.range(edge, T, None, 10)
    assert not (await store.range(SCOPE, T.model_copy(update=dict(from_ms=110)), None, 10)).items
    with pytest.raises(PermissionError):
        await store.verify(SCOPE.model_copy(update=dict(expires_at_utc=AS_OF)), (a,))


async def test_snapshot_revocation(store):
    await store.append(event())
    cov = Coverage(**KEY)
    fields = dict(
        target=T,
        input_version=1,
        processed_through=1,
        coverage=cov,
        computation_version="1",
        evidence_refs=(EventRef(**KEY, event_id="a", revision=1),),
    )
    s = Summary(**fields, granularity="session", summary_id="s", text="ok")
    w = Window(
        **fields,
        granularity="event",
        analysis=Analysis(window=T, message_count=1, processed_through=1, coverage=cov),
    )
    await store.publish(s)
    await store.publish(w)
    version = await store.version(T)
    assert version.summary_version
    assert set(await store.snapshots(SCOPE, T, version)) == {s, w}
    await store.append(event(rev=2, text=None))
    assert not await store.snapshots(SCOPE, T, version)
    assert not await store.snapshots(SCOPE, T, await store.version(T))
    with pytest.raises(ValueError):
        await store.publish(s)
