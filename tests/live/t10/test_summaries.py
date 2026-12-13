from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from app.live.contracts import EventRef, LiveEvent, SearchSpec
from app.live.orchestration.budget import BudgetLimits, SharedBudget
from app.live.retrieval import LiveRetrieval
from app.live.storage import SqlEventStore, metadata
from app.live.summaries import SummaryBuilder
from tests.live.shared.fakes import AS_OF, DANMAKU, SCOPE


@pytest.fixture
async def store(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(metadata.create_all)
        yield SqlEventStore(engine, clock=lambda: AS_OF)
    finally:
        await engine.dispose()


def event(key, start, end, text="同样的弹幕", revision=1):
    return LiveEvent(
        room_id="42",
        live_session_id="501",
        source_type="danmaku",
        event_id=key,
        start_ms=start,
        end_ms=end,
        text=text,
        revision=revision,
        received_at_utc=AS_OF,
        op="upsert" if text else "delete",
    )


async def test_tree_handles_crossing_then_rerenders_after_withdrawal(store):
    records = (
        event("1", 1, 10),
        event("2", 299_999, 300_010, "跨过时间段"),
        event("3", 301_000, 301_001),
    )
    await store.append_page(DANMAKU, records, "3", complete=True)
    builder = SummaryBuilder(store)
    result = await builder.refresh(SCOPE, DANMAKU)
    root = result[-1]
    assert not root.coverage.missing and root.granularity == "session"
    by_id = {item.summary_id: item for item in result}
    left, right = [by_id[key] for key in root.child_ids]
    assert left.target.to_ms == right.target.from_ms == 300_010
    assert "时间段" in left.text and [ref.event_id for ref in left.evidence_refs] == ["1", "2"]
    assert [ref.event_id for ref in right.evidence_refs] == ["3"]
    assert all(by_id[key].granularity == "chunk" for key in left.child_ids + right.child_ids)
    assert (await builder.refresh(SCOPE, DANMAKU))[-1] == root

    reader = LiveRetrieval(store, clock=lambda: AS_OF)
    spec = SearchSpec(operation="summary", targets=(DANMAKU,), granularity="session")

    async def search():
        return await reader.search(SCOPE, spec, SharedBudget(BudgetLimits()))

    assert {item.event_id for item in (await search()).items} == {"1", "2", "3"}
    await store.append(event("2", 299_999, 300_010, text=None, revision=2))
    assert not (await search()).items
    revised = (await builder.refresh(SCOPE, DANMAKU))[-1]
    assert revised.input_version == root.input_version + 1
    assert "跨过时间段" not in revised.text
    assert {item.event_id for item in (await search()).items} == {"1", "3"}


async def test_empty_and_partial_are_distinguished(store):
    summary = (await SummaryBuilder(store).refresh(SCOPE, DANMAKU))[-1]
    assert summary.coverage.missing and not summary.evidence_refs
    midpoint = DANMAKU.model_copy(update={"to_ms": 300_000, "ended_at_utc": None})
    await store.append_page(midpoint, (event("1", 123, 124),), "1", complete=True)
    summary = (await SummaryBuilder(store).refresh(SCOPE, DANMAKU))[-1]
    assert summary.coverage.covered[0].end_ms == 300_000
    assert summary.coverage.missing[0].start_ms == 300_000
    assert "覆盖不完整" in summary.text


async def test_untrusted_ranges_do_not_reach_store():
    store = AsyncMock()
    builder = SummaryBuilder(store)
    revoked = SCOPE.model_copy(update={"ranges": ()})
    with pytest.raises(PermissionError):
        await builder.refresh(revoked, DANMAKU)
    with pytest.raises(ValueError, match="closed"):
        await builder.refresh(SCOPE, DANMAKU.model_copy(update={"ended_at_utc": None}))
    assert not store.mock_calls


async def test_pagination_limit_marks_unread_tail(store, monkeypatch):
    await store.append_page(DANMAKU, (event("1", 30, 31), event("2", 50, 51)), "2", complete=True)
    monkeypatch.setattr("app.live.summaries._MAX_PAGES", 1)
    monkeypatch.setattr("app.live.summaries._PAGE_SIZE", 1)
    summary = (await SummaryBuilder(store).refresh(SCOPE, DANMAKU))[-1]
    assert summary.evidence_refs == (
        EventRef(
            room_id="42", live_session_id="501", source_type="danmaku", event_id="1", revision=1
        ),
    )
    assert summary.coverage.missing[0].start_ms == 30
    assert summary.coverage.missing[0].end_ms == DANMAKU.to_ms


@pytest.mark.parametrize("overlap,burst", [(False, False), (True, False), (False, True)])
async def test_confirmed_lexical_change_splits_without_cutting_raw_event(store, overlap, burst):
    shift = 0 if burst else 35_000
    records = (
        event("1", 100, 200, "Redis 缓存容量"),
        event("2", 300, shift + 550 if overlap else 400, "Redis 缓存命中"),
        event("3", shift + 500, shift + 600, "MySQL 索引回表"),
        event("4", shift + 700, shift + 800, "MySQL 索引排序"),
    )
    await store.append_page(DANMAKU, records, "4", complete=True)
    items = await SummaryBuilder(store).refresh(SCOPE, DANMAKU)
    by_id = {item.summary_id: item for item in items}
    topics = [by_id[key] for key in items[-1].child_ids]

    if overlap or burst:
        assert len(topics) == 1
        assert "时间段" in topics[0].text
        return

    first, second = topics
    assert first.target.to_ms == second.target.from_ms == 35_500
    for topic, expected in zip(topics, (["1", "2"], ["3", "4"]), strict=True):
        assert "按词项切分" in topic.text
        assert not topic.coverage.missing
        assert [ref.event_id for ref in topic.evidence_refs] == expected
        assert [
            ref.event_id for key in topic.child_ids for ref in by_id[key].evidence_refs
        ] == expected


async def test_existing_tree_keeps_legacy_rule_until_content_changes(store, monkeypatch):
    records = (
        event("1", 100, 200, "Redis 缓存容量"),
        event("2", 300, 400, "Redis 缓存命中"),
        event("3", 35_500, 35_600, "MySQL 索引回表"),
        event("4", 35_700, 35_800, "MySQL 索引排序"),
    )
    await store.append_page(DANMAKU, records, "4", complete=True)
    builder = SummaryBuilder(store)
    with monkeypatch.context() as legacy:
        legacy.setattr("app.live.summaries._RULE", "time-segment-extracts-v1")
        before = (await builder.refresh(SCOPE, DANMAKU))[-1]
    assert len(before.child_ids) == 1
    assert (await builder.refresh(SCOPE, DANMAKU))[-1] == before

    await store.append(event("4", 35_700, 35_800, "MySQL 索引覆盖", revision=2))
    rebuilt = await builder.refresh(SCOPE, DANMAKU)
    assert len(rebuilt[-1].child_ids) == 2
    snapshots = await store.snapshots(SCOPE, DANMAKU, await store.version(DANMAKU))
    assert {s.computation_version for s in snapshots} == {"lexical-topic-extracts-v2"}
