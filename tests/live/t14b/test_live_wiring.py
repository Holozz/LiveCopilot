import asyncio
from datetime import timedelta
from unittest.mock import AsyncMock, call, patch

import httpx
import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from app.config.settings import LiveWorkerRoom, LiveWorkerSession, Settings
from app.core.time import utcnow
from app.live.contracts import (
    AccessScope,
    Answer,
    LiveCitation,
    LiveContext,
    LiveEvent,
    LiveRequest,
    LiveResult,
    TaskResult,
)
from app.live.runtime.service import LiveService
from app.live.runtime.streamhub import StreamHub
from app.live.runtime.worker import LiveWorker
from app.live.storage import SqlEventStore, metadata
from tests.live.shared.fakes import DANMAKU


async def test_retraction_during_auth_recheck_discards_all_output(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'live.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(metadata.create_all)
        store = SqlEventStore(engine)
        now = utcnow()
        anchor = now.replace(microsecond=now.microsecond // 1000 * 1000)
        event = LiveEvent(
            room_id=DANMAKU.room_id,
            live_session_id=DANMAKU.live_session_id,
            source_type="danmaku",
            event_id="9",
            start_ms=1,
            end_ms=2,
            revision=1,
            received_at_utc=anchor,
            op="upsert",
            text="source text",
        )
        await store.append(event)
        scope = AccessScope(
            principal_id="7",
            authz_version="test",
            ranges=(DANMAKU,),
            expires_at_utc=anchor + timedelta(minutes=1),
        )
        context = AsyncMock()
        context.resolve.return_value = LiveContext(
            trace_id="run",
            scope=scope,
            targets=(DANMAKU,),
            as_of=anchor,
            timezone="UTC",
        )
        graph = AsyncMock()
        citation = LiveCitation(
            **event.model_dump(exclude={"op", "text", "received_at_utc"}),
            claim_id="claim",
            evidence_id="event-9",
        )
        graph.run.return_value = LiveResult(
            trace_id="run",
            kind="TASK",
            status="ok",
            answer="source text",
            results=(
                TaskResult(
                    task_id="qa",
                    capability="qa",
                    status="ok",
                    typed_output=Answer(text="source text"),
                    evidence_refs=(citation,),
                ),
            ),
            citations=(citation,),
        )
        service = LiveService(context, graph, {}, AsyncMock(), store=store)
        context.recheck.return_value = True
        req = LiveRequest(message="刚才有哪些弹幕")
        assert (await service.run(req, "7", "run")).status == "ok"

        async def retract(*_):
            await store.append(
                event.model_copy(update={"revision": 2, "op": "delete", "text": None})
            )
            return True

        context.recheck.side_effect = retract
        items = [item async for item in service.stream(req, "7", "run")]
        assert all(item["event"] != "token" for item in items)
        assert items[-2]["data"]["warnings"] == ["stale_evidence"]
        assert "source text" not in str(items[-2])
    finally:
        await engine.dispose()


async def test_worker_lock_has_one_holder(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'live.db'}")
    try:
        store = SqlEventStore(engine)
        settings = Settings(
            live_analysis_enabled=True,
            live_worker_sessions=(
                LiveWorkerSession(
                    principal_id="7",
                    room_id="42",
                    live_session_id="501",
                ),
            ),
            streamhub_copilot_sync_token="",
        )
        async with httpx.AsyncClient() as http:
            left = LiveWorker(settings, store, StreamHub(settings, http), http, None)
            right = LiveWorker(settings, store, StreamHub(settings, http), http, None)
            started = asyncio.Event()
            finish = asyncio.Event()

            async def consume(*_):
                started.set()
                await finish.wait()

            left._consume = consume
            right._consume = AsyncMock()
            async with asyncio.TaskGroup() as tg:
                tg.create_task(left.run_once())
                await started.wait()
                try:
                    await right.run_once()
                    right._consume.assert_not_awaited()
                finally:
                    finish.set()
            await right.run_once()
            right._consume.assert_awaited_once()
    finally:
        await engine.dispose()


@pytest.mark.parametrize(("active", "expected"), [(None, 3), (0.25, 0.25), (5, 3)])
async def test_worker_shortens_only_the_next_poll_after_progress(tmp_path, active, expected):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'poll.db'}")
    settings = Settings(
        live_analysis_enabled=True,
        live_poll_seconds=3,
        live_active_poll_seconds=active,
        live_worker_rooms=(LiveWorkerRoom(principal_id="7", room_id="42"),),
        streamhub_copilot_sync_token="",
    )
    try:
        async with httpx.AsyncClient() as http:
            worker = LiveWorker(
                settings, SqlEventStore(engine), StreamHub(settings, http), http, None
            )
            worker.run_once = AsyncMock(
                side_effect=[True, False, OSError(), asyncio.CancelledError()]
            )
            with patch("app.live.runtime.worker.asyncio.sleep", new_callable=AsyncMock) as sleep:
                with pytest.raises(asyncio.CancelledError):
                    await worker.run()
                assert sleep.await_args_list == [call(expected), call(3), call(3)]
    finally:
        await engine.dispose()


async def test_worker_activity_requires_committed_index_progress(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'progress.db'}")
    now = utcnow().replace(microsecond=0)
    live = DANMAKU.model_copy(
        update={"started_at_utc": now - timedelta(hours=1), "ended_at_utc": None}
    )
    scope = AccessScope(
        principal_id="7",
        authz_version="test",
        expires_at_utc=now + timedelta(minutes=1),
        ranges=(live,),
    )
    settings = Settings(
        live_worker_rooms=(LiveWorkerRoom(principal_id="7", room_id=live.room_id),),
        streamhub_copilot_sync_token="",
    )
    try:
        async with httpx.AsyncClient() as http:
            hub = StreamHub(settings, http)
            hub.fetch_scope = AsyncMock(return_value=scope)
            worker = LiveWorker(settings, SqlEventStore(engine), hub, http, AsyncMock())
            worker._index = AsyncMock(side_effect=[0, None, OSError(), 0, 2])
            assert await worker.run_once()
            assert not await worker.run_once()
            assert not await worker.run_once()
            hub.fetch_scope.return_value = scope.model_copy(update={"ranges": (DANMAKU,)})
            assert not await worker.run_once()
            assert await worker.run_once()
    finally:
        await engine.dispose()


async def test_room_worker_switches_to_new_session(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'room.db'}")
    now = utcnow().replace(microsecond=0)
    first = DANMAKU.model_copy(
        update={"started_at_utc": now - timedelta(hours=2), "ended_at_utc": None}
    )
    current = first.model_copy(
        update={"live_session_id": "502", "started_at_utc": now - timedelta(minutes=15)}
    )
    scope = AccessScope(
        principal_id="7",
        authz_version="test",
        expires_at_utc=now + timedelta(minutes=1),
        ranges=(first,),
    )
    settings = Settings(
        live_analysis_enabled=True,
        live_worker_rooms=(LiveWorkerRoom(principal_id="7", room_id=first.room_id),),
        streamhub_copilot_sync_token="",
    )
    try:
        async with httpx.AsyncClient() as http:
            hub = StreamHub(settings, http)
            hub.fetch_scope = AsyncMock(
                side_effect=[scope, scope.model_copy(update={"ranges": (first, current)})]
            )
            worker = LiveWorker(settings, SqlEventStore(engine), hub, http, None)
            worker._analysis = AsyncMock()
            await worker.run_once()
            await worker.run_once()
            assert [call.args[1].live_session_id for call in worker._analysis.await_args_list] == [
                first.live_session_id,
                current.live_session_id,
            ]
            assert all(
                call.args[0]["live_session_ids"] == [] for call in hub.fetch_scope.await_args_list
            )
    finally:
        await engine.dispose()


async def test_worker_can_publish_closed_summary_without_model(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'summary.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(metadata.create_all)
        store = SqlEventStore(engine)
        now = utcnow().replace(microsecond=0)
        target = DANMAKU.model_copy(
            update={
                "started_at_utc": now - timedelta(minutes=11),
                "ended_at_utc": now - timedelta(minutes=1),
            }
        )
        scope = AccessScope(
            principal_id="7",
            authz_version="test",
            expires_at_utc=now + timedelta(minutes=1),
            ranges=(target,),
        )
        state = Settings(
            live_summaries_enabled=True,
            streamhub_copilot_sync_token="",
            live_worker_sessions=(
                LiveWorkerSession(
                    principal_id="7",
                    room_id=target.room_id,
                    live_session_id=target.live_session_id,
                ),
            ),
        )
        await store.append(
            LiveEvent(
                room_id=target.room_id,
                live_session_id=target.live_session_id,
                source_type="danmaku",
                event_id="1",
                revision=1,
                start_ms=1,
                end_ms=2,
                received_at_utc=now,
                text="之前的弹幕",
                op="upsert",
            )
        )
        async with httpx.AsyncClient() as http:
            hub = StreamHub(state, http)
            hub.fetch_scope = AsyncMock(return_value=scope)
            worker = LiveWorker(state, store, hub, http, None)
            await worker.run_once()
        items = await store.snapshots(scope, target, await store.version(target))
        parent = next(record for record in items if record.granularity == "session")
        assert "之前的弹幕" in parent.text and parent.coverage.missing
        assert parent.child_ids
    finally:
        await engine.dispose()


async def test_worker_will_not_index_ungranted_same_session_source(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'live.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(metadata.create_all)
        store = SqlEventStore(engine)
        now = utcnow()
        await store.append(
            LiveEvent(
                room_id=DANMAKU.room_id,
                live_session_id=DANMAKU.live_session_id,
                source_type="transcript",
                event_id="a",
                revision=1,
                start_ms=5,
                end_ms=7,
                received_at_utc=now.replace(microsecond=0),
                op="upsert",
                text="private",
            )
        )
        index = AsyncMock(batch_size=32)
        settings = Settings(
            live_worker_sessions=(
                LiveWorkerSession(
                    principal_id="7",
                    room_id=DANMAKU.room_id,
                    live_session_id=DANMAKU.live_session_id,
                ),
            ),
            streamhub_copilot_sync_token="",
        )
        async with httpx.AsyncClient() as http:
            hub = StreamHub(settings, http)
            hub.fetch_scope = AsyncMock(
                return_value=AccessScope(
                    principal_id="7",
                    authz_version="test",
                    expires_at_utc=now.replace(microsecond=0) + timedelta(minutes=1),
                    ranges=(DANMAKU,),
                )
            )
            worker = LiveWorker(settings, store, hub, http, index)
            await worker.run_once()
        index.process.assert_not_awaited()
        assert (await store.version(DANMAKU)).indexed_through == 0
    finally:
        await engine.dispose()
