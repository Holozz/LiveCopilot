from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from app.live.contracts import (
    Coverage,
    EventRef,
    IndexHit,
    IndexResult,
    Limits,
    LiveChunk,
    LiveEvent,
    SearchSpec,
    Summary,
)
from app.live.orchestration.budget import BudgetLimits, SharedBudget
from app.live.retrieval import LiveRetrieval
from app.live.storage import SqlEventStore, metadata
from tests.live.shared.fakes import AS_OF, DANMAKU as T, SCOPE, TRANSCRIPT as TR, Clock

K = Limits(sparse_k=50, dense_k=50, fusion_k=30, rerank_n=5)


def ev(key, at, t=T, text="Redis", rev=1):
    return LiveEvent(
        room_id=t.room_id,
        live_session_id=t.live_session_id,
        source_type=t.source_type,
        event_id=key,
        start_ms=at,
        end_ms=at + 10,
        revision=rev,
        text=text,
        op="upsert" if text else "delete",
        received_at_utc=AS_OF,
    )


def ref(e):
    return EventRef(**e.model_dump(include=set(EventRef.model_fields)))


def hit(e, rank=1):
    return IndexHit(
        chunk=LiveChunk(
            **e.model_dump(
                include={"room_id", "live_session_id", "source_type", "start_ms", "end_ms"}
            ),
            chunk_id=f"chunk-{rank}",
            chunk_revision=1,
            text="never trust indexed text",
            events=(ref(e),),
            rule_version="1",
        ),
        score=1 / rank,
        rank=rank,
    )


def result(*events, channels=("keyword", "dense")):
    return IndexResult(
        items=tuple(hit(e, i + 1) for i, e in enumerate(events)),
        channels=channels,
        fusion="server_rrf" if len(channels) > 1 else "none",
        status="ok" if events else "empty",
    )


def budget(**kw):
    return SharedBudget(BudgetLimits(**kw))


@pytest.fixture
async def store(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path/'db'}")
    async with engine.begin() as conn:
        await conn.run_sync(metadata.create_all)
    try:
        yield SqlEventStore(engine, clock=Clock().now)
    finally:
        await engine.dispose()


async def test_timeline(store):
    await store.append_page(T, tuple(ev(str(i), i * 10) for i in range(10)), "10", complete=True)
    engine = LiveRetrieval(store, clock=Clock().now)
    spec = SearchSpec(
        operation="range", targets=(T.model_copy(update=dict(from_ms=5, to_ms=90)),), page_size=3
    )
    found = []
    while True:
        page = await engine.search(SCOPE, spec, budget())
        assert page.status == "ok"
        found.extend(x.event_id for x in page.items)
        if not page.next_cursor:
            break
        spec = spec.model_copy(update={"cursor": page.next_cursor})
    assert found == list(map(str, range(9)))
    limited = SCOPE.model_copy(update=dict(ranges=spec.targets))
    edge = await engine.search(limited, spec.model_copy(update=dict(cursor=None)), budget())
    assert edge.items[0].event_id == "1"
    with pytest.raises(ValueError):
        await engine.search(limited, spec, budget())
    await store.append(ev("late", 7))
    with pytest.raises(ValueError):
        await engine.search(SCOPE, spec, budget())


async def test_associate_and_anchor(store):
    for t, ts in [(T, [10, 30, 50, 70, 90]), (TR, [20, 40, 60, 80])]:
        await store.append_page(t, tuple(ev(str(i), i, t) for i in ts), "100", complete=True)
    engine = LiveRetrieval(store, clock=Clock().now)
    spec = SearchSpec(operation="associate", targets=(T, TR), page_size=2)
    times = []
    for _ in range(10):
        page = await engine.search(SCOPE, spec, budget())
        times.extend(x.start_ms for x in page.items)
        if not page.next_cursor:
            break
        spec = spec.model_copy(update=dict(cursor=page.next_cursor))
    assert times == list(range(10, 100, 10))
    spec = SearchSpec(
        operation="neighbors", targets=(T,), anchor_event=ref(ev("50", 50)), page_size=2
    )
    page = await engine.search(SCOPE, spec, budget())
    assert [x.start_ms for x in page.items] == [30, 70]
    nxt = await engine.search(
        SCOPE, spec.model_copy(update=dict(cursor=page.next_cursor)), budget()
    )
    assert [x.start_ms for x in nxt.items] == [10, 90] and nxt.next_cursor is None
    with pytest.raises(PermissionError):
        await engine.search(SCOPE, spec.model_copy(update=dict(targets=(TR,))), budget())


@pytest.mark.parametrize("mode", ["keyword", "dense", "hybrid"])
async def test_cold_and_unindexed(store, mode):
    first, late = ev("1", 100), ev("2", 50)
    await store.append_page(T, (first,), "1", complete=True)
    await store.ack("index", T, 1, 0)
    await store.append(late)
    index = AsyncMock()
    channels = ("keyword", "dense") if mode == "hybrid" else (mode,)
    index.search.return_value = result(first, first, channels=channels)
    reranker = AsyncMock()
    reranker.rerank.return_value = [(1, 0.99), (0, 0.8)]
    engine = LiveRetrieval(store, index, reranker, clock=Clock().now)
    spec = SearchSpec(operation=mode, targets=(T,), query="Redis", limits=K)
    b = budget()
    page = await engine.search(SCOPE, spec, b)
    assert b.usage().model_calls == b.usage().tool_calls == 1
    assert [x.event_id for x in page.items] == ["2", "1"]
    assert page.items[1].retrieval_channels == (*channels, "sql")
    assert all(x.text == "Redis" for x in page.items)
    assert "partial_coverage" in page.warnings if mode != "keyword" else not page.warnings
    index.search.assert_awaited_once_with(SCOPE, (T,), "Redis", mode, K)
    reranker.rerank.assert_awaited_once_with("Redis", ["Redis", "Redis"], top_n=2)


async def test_stale_refill_and_cross_room(store):
    a = ev("1", 10)
    await store.append_page(T, (a, ev("2", 20)), "2", complete=True)
    await store.append(ev("1", 10, text=None, rev=2))
    await store.ack("index", T, 3, 0)
    index = AsyncMock()
    foreign = T.model_copy(update={"room_id": "43"})
    index.search.return_value = result(a, ev("3", 30, foreign, "secret"))
    reranker = AsyncMock()
    reranker.rerank.side_effect = OSError
    engine = LiveRetrieval(store, index, reranker, clock=Clock().now)
    spec = SearchSpec(operation="hybrid", targets=(T,), query="Redis", limits=K)
    with pytest.raises(PermissionError):
        await engine.search(SCOPE, spec.model_copy(update=dict(targets=(T, foreign))), budget())
    index.search.assert_not_called()
    page = await engine.search(SCOPE, spec, budget())
    assert [x.event_id for x in page.items] == ["2"] and "stale_evidence" in page.warnings
    assert reranker.rerank.await_args.args[1] == ["Redis"]
    index.search.side_effect = OSError
    fallback = await engine.search(SCOPE, spec, budget())
    assert fallback.status == "partial" and fallback.items[0].retrieval_channels == ("sql",)
    assert (await engine.search(SCOPE, spec, budget(tools=0))).status == "unavailable"


async def test_session_slots_and_stale_during_rerank(store):
    other = T.model_copy(update=dict(live_session_id="502"))
    scope = SCOPE.model_copy(update=dict(ranges=(T, other)))
    a, b, c = ev("a", 10), ev("b", 20), ev("a", 10, other)
    await store.append_page(T, (a, b), "2", complete=True)
    await store.append_page(other, (c,), "1", complete=True)
    index = AsyncMock()
    index.search.side_effect = [result(a, b), result(c), result(a, b), result(c)]
    spec = SearchSpec(
        operation="hybrid",
        targets=(T, other),
        query="Redis",
        limits=K.model_copy(update=dict(rerank_n=2)),
    )
    rerank = AsyncMock()
    rerank.rerank.return_value = [(0, 1.0), (2, 0.9), (1, 0.2)]
    engine = LiveRetrieval(store, index, rerank, clock=Clock().now)
    page = await engine.search(scope, spec, budget())
    assert [x.live_session_id for x in page.items] == ["501", "502"]

    async def mutate(*args, **kwargs):
        await store.append(ev("a", 10, text=None, rev=2))
        return [(0, 1.0), (2, 0.9), (1, 0.2)]

    rerank.rerank.side_effect = mutate
    stale = await engine.search(scope, spec, budget())
    assert not stale.items and stale.warnings == ("stale_evidence",)


async def test_summary(store):
    a = ev("1", 100)
    await store.append(a)
    snapshot = Summary(
        summary_id="s",
        text="内容摘要",
        target=T,
        granularity="session",
        input_version=1,
        processed_through=1,
        computation_version="v1",
        coverage=Coverage(
            room_id=T.room_id, live_session_id=T.live_session_id, source_type=T.source_type
        ),
        evidence_refs=(ref(a),),
    )
    await store.publish(snapshot)
    engine = LiveRetrieval(store, clock=Clock().now)
    spec = SearchSpec(operation="summary", targets=(T,), granularity="session")
    page = await engine.search(SCOPE, spec, budget())
    assert page.items[0].text == "内容摘要" and page.items[0].event_id == "1"
    await store.append(ev("1", 100, rev=2))
    assert (await engine.search(SCOPE, spec, budget())).status == "unavailable"


async def test_overlapping_windows_consume_ties_before_cursor(store):
    events = tuple(ev(str(i), 10 * i) for i in range(5))
    await store.append_page(T, events, "5", complete=True)
    engine = LiveRetrieval(store, clock=Clock().now)
    spec = SearchSpec(
        operation="range",
        targets=(T, T, T.model_copy(update=dict(from_ms=15, to_ms=37))),
        page_size=1,
    )
    for n in range(5):
        page = await engine.search(SCOPE, spec, budget())
        assert [x.event_id for x in page.items] == [str(n)]
        if n == 0:
            # Index progress alone does not invalidate a content cursor.
            await store.ack("index", T, 5, 0)
        spec = spec.model_copy(update={"cursor": page.next_cursor})
    assert not spec.cursor
