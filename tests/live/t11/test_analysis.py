import asyncio
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from app.live.analysis import AnalysisHandler, WindowConsumer
from app.live.contracts import InputRef, LiveEvent, TaskSpec
from app.live.orchestration import project
from app.live.orchestration.budget import BudgetLimits, SharedBudget
from app.live.storage import SqlEventStore, metadata
from tests.live.shared.fakes import AS_OF, CONTEXT, DANMAKU as T, SCOPE, Clock


@pytest.fixture
async def store(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path/'window.db'}")
    async with engine.begin() as c:
        await c.run_sync(metadata.create_all)
    try:
        yield SqlEventStore(engine, clock=Clock().now)
    finally:
        await engine.dispose()


def msg(key, at, rev=1, text="Redis 好快"):
    return LiveEvent(
        room_id=T.room_id,
        live_session_id=T.live_session_id,
        source_type="danmaku",
        event_id=key,
        start_ms=at,
        end_ms=at + 1,
        revision=rev,
        op="upsert" if text else "delete",
        text=text,
        received_at_utc=AS_OF,
    )


async def read(store, consumer, *, goal="分析", special=None, budget=None, scope=SCOPE):
    task = TaskSpec(task_id="a1", capability="analysis", goal=goal, targets=(consumer.target,))
    context = CONTEXT.model_copy(update={"targets": task.targets, "scope": scope})
    return await AnalysisHandler(store, special=special)(
        task, context, (), budget or SharedBudget(BudgetLimits())
    )


async def refresh(store, consumer):
    start = await store.progress("analysis", T)
    version = await store.version(T)
    batch = await store.changes("analysis", T, start, 1)
    through = await consumer.process(batch, version, start)
    if through > start:
        assert await store.ack("analysis", T, through, start)
    return through


async def test_partial_coverage_only_feeds_observed_topics_to_drafts(store):
    await store.append(msg("a", 410000, text="Redis Redis"))
    consumer = WindowConsumer(store, SCOPE, T)
    await refresh(store, consumer)
    result = await read(store, consumer)
    assert result.warnings == ("partial_coverage",)
    draft = TaskSpec(
        task_id="d",
        capability="draft",
        goal="分析弹幕话题，根据话题写两条弹幕",
        targets=(T,),
        depends_on=("a1",),
        inputs=tuple(InputRef(task_id="a1", field=f) for f in ("window", "topics")),
    )
    inputs = project(draft, {"a1": result})
    assert inputs and inputs[0].topics == ("Redis",)
    assert inputs[0].window == T.model_copy(update={"from_ms": 300000})
    for goal in ("按话题精确统计数量再写弹幕", "根据话题和情绪写弹幕"):
        assert project(draft.model_copy(update={"goal": goal}), {"a1": result}) is None
    degraded = result.model_copy(update={"warnings": ("partial_coverage", "degraded")})
    assert project(draft, {"a1": degraded}) is None
    empty = result.typed_output.model_copy(update={"topics": ()})
    assert project(draft, {"a1": result.model_copy(update={"typed_output": empty})}) is None


async def test_temporal_replay_and_retraction(store):
    consumer = WindowConsumer(store, SCOPE, T)
    a = msg("a", 300000)
    b = msg("b", 300999)
    await store.append_page(T, (a, b, a, msg("outside", 299999)), "5", complete=True)
    await store.append(msg("right", 600000))
    await store.append(a.model_copy(update={"room_id": "44"}))
    assert await refresh(store, consumer) == 4
    assert consumer.last_stats.peak_second == 300
    assert consumer.last_stats.peak_count == 2
    assert consumer.last_stats.frequency_per_second == pytest.approx(2 / 300)
    result = await read(store, consumer)
    assert result.status == "ok"
    assert result.typed_output.message_count == 2
    assert result.typed_output.topics == ("Redis", "好快")
    assert [e.event_id for e in result.evidence_refs] == ["a", "b"]

    await store.append(msg("b", 300999, 2, None))
    await store.append(b)
    assert (await read(store, consumer)).status == "unavailable"
    await refresh(store, consumer)
    assert (await read(store, consumer)).typed_output.message_count == 1
    await store.append(msg("late", 300010))
    await store.append(msg("a", 200000, 2))
    await refresh(store, consumer)
    result = await read(store, consumer)
    assert [e.event_id for e in result.evidence_refs] == ["late"]
    assert await store.progress("index", T) == 0


async def test_recovery_and_idle_tick(store):
    await store.append(msg("old", 100))
    now = T.model_copy(update={"to_ms": 300000})
    c = WindowConsumer(store, SCOPE, now)
    version = await store.version(now)
    changes = await store.changes("analysis", T, 0, 10)
    with pytest.raises(ValueError):
        await c.process((), version, 0)
    with pytest.raises(ValueError):
        await c.process(changes * 2, version, 0)
    # Process stopped between publish and progress confirmation.
    assert await c.process(changes, version, 0) == 1
    assert await refresh(store, c) == 1
    assert c.last_stats.count == 1
    later = WindowConsumer(store, SCOPE, T)
    assert await refresh(store, later) == 1
    result = await read(store, later)
    assert result.typed_output.message_count == 0
    assert result.warnings == ("partial_coverage",)
    await store.append(msg("other", 410000).model_copy(update={"source_type": "transcript"}))
    assert (await read(store, later)).status == "unavailable"
    assert await refresh(store, later) == 2
    assert later.last_stats.count == 0
    with pytest.raises(ValueError):
        await c.process(changes, version, 0)


async def test_optional_concurrent_enrichment(store):
    await store.append_page(T, (msg("a", 450000),), "4", complete=True)
    barrier = asyncio.Barrier(2)
    calls = []

    async def cluster(items):
        calls.append(items)
        await barrier.wait()
        return ("缓存",)

    async def fail(items):
        calls.append(items)
        await barrier.wait()
        raise OSError

    c = WindowConsumer(store, SCOPE, T, semantic=cluster, sentiment=fail, timeout_seconds=1)
    await refresh(store, c)
    assert calls[0] is calls[1]
    result = await read(store, c, goal="分析情绪")
    assert result.status == "partial" and result.warnings == ("degraded",)
    assert result.typed_output.topics == ("缓存",)
    assert result.typed_output.sentiment is None
    assert result.typed_output.message_count == 1

    c = WindowConsumer(store, SCOPE, T)
    await refresh(store, c)
    assert (await read(store, c, goal="分析情绪")).warnings == ("unsupported",)


async def test_query_scope_and_special_tool(store):
    await store.append_page(T, (msg("a", 450000),), "4", complete=True)
    c = WindowConsumer(store, SCOPE, T)
    await refresh(store, c)
    tool = AsyncMock(return_value=("限定话题",))
    tools = {"专项": tool}
    budget = SharedBudget(BudgetLimits())
    assert (await read(store, c, special=tools)).status == "ok"
    revoked = SCOPE.model_copy(update={"ranges": ()})
    assert (
        await read(store, c, goal="专项", special=tools, scope=revoked)
    ).error_code == "forbidden"
    tool.assert_not_awaited()
    result = await read(store, c, goal="专项", special=tools, budget=budget)
    assert result.typed_output.topics == ("限定话题",)
    assert budget.usage().tool_calls == 1
    assert (await read(store, c)).typed_output.topics != ("限定话题",)
    tool.side_effect = OSError()
    assert (await read(store, c, goal="专项", special=tools)).warnings == ("degraded",)
    limited = SharedBudget(BudgetLimits(tools=0))
    assert (await read(store, c, goal="专项", special=tools, budget=limited)).warnings == (
        "budget_exhausted",
    )
    assert tool.await_count == 2


async def test_race_during_processing(store):
    await store.append(msg("a", 400000))

    async def race(items):
        await store.append(msg("b", 400000))
        return "正向"

    c = WindowConsumer(store, SCOPE, T, sentiment=race)
    with pytest.raises(ValueError, match="stale"):
        await refresh(store, c)
    assert await store.progress("analysis", T) == 0
    assert c.last_stats is None
    assert (await read(store, c)).status == "unavailable"


async def test_live_request_between_window_ticks(store):
    target = T.model_copy(update={"from_ms": 329001, "to_ms": 599001, "ended_at_utc": None})
    await store.append_page(T, (msg("recent", 400000), msg("outside", 329000)), "0")
    context = CONTEXT.model_copy(update={"targets": (target,)})
    task = TaskSpec(task_id="sample", capability="analysis", goal="统计弹幕", targets=(target,))
    budget = SharedBudget(BudgetLimits())
    result = await AnalysisHandler(store, read_live=True)(task, context, (), budget)
    assert result.status == "partial"
    assert result.warnings == ("partial_coverage",)
    assert result.typed_output.message_count == 1
    assert [r.event_id for r in result.evidence_refs] == ["recent"]
    assert not await store.snapshots(SCOPE, target, await store.version(target))
    assert budget.usage().tool_calls == 1
