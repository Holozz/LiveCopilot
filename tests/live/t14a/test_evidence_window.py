"""A time filter may cross a sentence. An authorization boundary may not."""

from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from app.live.context import LiveContextProvider
from app.live.contracts import Answer, LiveCitation, LiveEvent, LiveRequest, TaskResult
from app.live.orchestration import LiveGraph
from app.live.storage import SqlEventStore, metadata
from app.providers.fake import OfflineLLMProvider
from tests.live.shared.fakes import AS_OF, SCOPE, TRANSCRIPT, Clock


@pytest.mark.parametrize(
    ("grant_start", "expected"), [(0, ["overlap", "inside"]), (300000, ["inside"])]
)
async def test_grant_and_query_are_distinct(grant_start, expected):
    clock = Clock()
    grant = TRANSCRIPT.model_copy(update={"from_ms": grant_start})
    fetch = AsyncMock(return_value=SCOPE.model_copy(update={"ranges": (grant,)}))
    provider = LiveContextProvider(fetch, clock=clock.now)
    req = LiveRequest(message="总结最近五分钟", source_types=("transcript",))
    ctx = await provider.resolve("17", req, AS_OF, trace_id="scope")
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as c:
            await c.run_sync(metadata.create_all)
        store = SqlEventStore(engine, clock=clock.now)
        for name, start, end in (
            ("before", 299000, 300000),
            ("overlap", 299000, 301000),
            ("inside", 301000, 302000),
        ):
            await store.append(
                LiveEvent(
                    room_id="42",
                    live_session_id="501",
                    source_type="transcript",
                    event_id=name,
                    revision=1,
                    start_ms=start,
                    end_ms=end,
                    received_at_utc=AS_OF,
                    op="upsert",
                    text=name,
                )
            )

        async def qa(task, context, inputs, budget):
            page = await store.range(context.scope, task.targets[0], None, 10)
            refs = tuple(
                LiveCitation(
                    room_id=e.room_id,
                    live_session_id=e.live_session_id,
                    source_type=e.source_type,
                    event_id=e.event_id,
                    revision=e.revision,
                    start_ms=e.start_ms,
                    end_ms=e.end_ms,
                    claim_id="claim",
                    evidence_id=e.event_id,
                )
                for e in page.items
            )
            return TaskResult(
                task_id=task.task_id,
                capability="qa",
                status="ok",
                typed_output=Answer(text="summary"),
                evidence_refs=refs,
            )

        result = await LiveGraph(OfflineLLMProvider()).run(ctx, req, {"qa": qa})
        assert [r.event_id for r in result.citations] == expected
        fetch.return_value = SCOPE.model_copy(update={"ranges": ctx.targets})
        assert await provider.recheck(ctx.scope, ctx.targets) == (grant_start == 300000)
    finally:
        await engine.dispose()
