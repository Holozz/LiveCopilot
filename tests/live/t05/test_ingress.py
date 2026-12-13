import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import create_async_engine

from app.live.ingress import ClosingPass, StreamHubReplay, replay_file
from app.live.storage import SqlEventStore, metadata
from tests.live.shared.fakes import AS_OF, DANMAKU, SCOPE, TRANSCRIPT

EXAMPLE = json.loads(
    (Path(__file__).parents[3] / "docs/live-contracts/messages.json").read_text(encoding="utf-8")
)
ACTIVE = DANMAKU.model_copy(update={"ended_at_utc": None})


@pytest.fixture
async def feed():
    replies = []

    def handler(request):
        assert request.method == "GET"
        assert request.url.path == EXAMPLE["path"]
        assert request.headers["Authorization"] == "Bearer sync"
        assert request.url.params["roomId"] == "42"
        after, response = replies.pop(0)
        assert request.url.params["afterId"] == after
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        yield StreamHubReplay(client, "https://live", SecretStr("sync")), replies
    assert not replies


async def test_replay_two_pages_overlap_and_close(feed):
    source, replies = feed
    store = AsyncMock()
    store.source_cursor.return_value = "9002"
    replies.extend(
        [
            ("8902", httpx.Response(200, json=EXAMPLE["ok"])),
            ("9001", httpx.Response(200, json=EXAMPLE["last"])),
        ]
    )
    assert await source.sync(store, ACTIVE, limit=1) == "partial"
    first, last = store.append_page.await_args_list
    assert first.args[2] == "9001" and last.args[2] == "9002"
    a, b = first.args[1][0], last.args[1][0]
    assert a.text == b.text and a.event_id != b.event_id
    assert a.start_ms == 300123 and a.end_ms == 300124 and a.revision == 1
    assert not first.kwargs["complete"] and not last.kwargs["complete"]
    replies.append(("0", httpx.Response(200, json=EXAMPLE["last"])))
    assert await source.sync(store, DANMAKU) == "partial"
    assert store.source_cursor.await_count == 1


async def test_closed_resume_preserves_partial_coverage_and_restarts_next_scan(feed):
    source, replies = feed
    store = AsyncMock()
    closing = ClosingPass(DANMAKU)
    final = {**EXAMPLE["last"]["data"], "coverage": "complete"}
    replies.extend(
        [
            ("0", httpx.Response(200, json=EXAMPLE["ok"])),
            ("9001", httpx.Response(503)),
            ("9001", httpx.Response(200, json={"success": True, "data": final})),
            ("0", httpx.Response(200, json={"success": True, "data": final})),
        ]
    )
    with pytest.raises(httpx.HTTPStatusError):
        await source.sync(store, DANMAKU, closing=closing)
    assert closing.after == 9001
    assert await source.sync(store, DANMAKU, closing=closing) == "partial"
    assert not store.append_page.await_args.kwargs["complete"]
    assert await source.sync(store, DANMAKU, closing=closing) == "complete"
    assert store.append_page.await_args.kwargs["complete"]
    store.source_cursor.assert_not_awaited()


async def test_closed_timeout_during_commit_retries_uncommitted_page(feed):
    source, replies = feed
    store = AsyncMock()
    closing = ClosingPass(DANMAKU)
    replies.extend(
        [
            ("0", httpx.Response(200, json=EXAMPLE["ok"])),
            ("9001", httpx.Response(200, json=EXAMPLE["last"])),
            ("9001", httpx.Response(200, json=EXAMPLE["last"])),
        ]
    )

    async def commit(target, events, cursor, **kwargs):
        if cursor == "9002":
            deadline.reschedule(asyncio.get_running_loop().time())
            await asyncio.Event().wait()

    deadline = asyncio.timeout(None)
    with pytest.raises(TimeoutError):
        async with deadline:
            store.append_page.side_effect = commit
            await source.sync(store, DANMAKU, closing=closing)
    assert closing.after == 9001
    store.append_page.side_effect = None
    assert await source.sync(store, DANMAKU, closing=closing) == "partial"
    assert closing.after == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"room_id": "43"},
        {"live_session_id": "502"},
        {"message_id": "0"},
        {"created_at_utc": "2026-12-12T09:59:59.999Z"},
        {"created_at_utc": "2026-12-12T10:10:00.000Z"},
        {"created_at_utc": "2026-12-12T10:05:00.1234Z"},
    ],
)
async def test_message_rejected_before_commit(feed, changes):
    source, replies = feed
    store = AsyncMock()
    data = EXAMPLE["ok"]["data"]
    data = {**data, "items": [{**data["items"][0], **changes}]}
    replies.append(("0", httpx.Response(200, json={"success": True, "data": data})))
    with pytest.raises(ValueError):
        await source.sync(store, DANMAKU)
    store.append_page.assert_not_awaited()


@pytest.mark.parametrize(
    "changes",
    [
        {"items": [], "next_after_id": "0"},
        {"next_after_id": "9002"},
        {"items": EXAMPLE["ok"]["data"]["items"] * 2},
    ],
)
async def test_bad_cursor(feed, changes):
    source, replies = feed
    store = AsyncMock()
    data = {**EXAMPLE["ok"]["data"], **changes}
    replies.append(("0", httpx.Response(200, json={"success": True, "data": data})))
    with pytest.raises(ValueError):
        await source.sync(store, DANMAKU)
    store.append_page.assert_not_awaited()


async def test_active_future_message_does_not_advance_cursor(feed):
    source, replies = feed
    store = AsyncMock()
    first = EXAMPLE["ok"]["data"]["items"][0]
    later = {**first, "message_id": "9002", "created_at_utc": "2026-12-12T10:10:00.000Z"}
    data = {**EXAMPLE["last"]["data"], "items": [first, later]}
    store.source_cursor.return_value = "0"
    replies.append(("0", httpx.Response(200, json={"success": True, "data": data})))
    assert await source.sync(store, ACTIVE) == "partial"
    assert store.append_page.await_args.args[2] == "9001"
    assert [row.event_id for row in store.append_page.await_args.args[1]] == ["9001"]
    refreshed = ACTIVE.model_copy(update={"to_ms": ACTIVE.to_ms + 1})
    store.source_cursor.return_value = "9001"
    replies.append(("8901", httpx.Response(200, json={"success": True, "data": data})))
    assert await source.sync(store, refreshed) == "partial"
    assert store.append_page.await_args.args[2] == "9002"


async def test_sync_access_and_failures(feed):
    source, replies = feed
    store = AsyncMock()
    for response in (httpx.Response(403), httpx.Response(200, json=EXAMPLE["forbidden"])):
        replies.append(("0", response))
        with pytest.raises(PermissionError):
            await source.sync(store, DANMAKU)
    with pytest.raises(ValueError):
        await source.sync(store, TRANSCRIPT)
    with pytest.raises(ValueError):
        await source.sync(store, DANMAKU, limit=101)
    async with httpx.AsyncClient() as client:
        with pytest.raises(PermissionError):
            StreamHubReplay(client, "https://live", SecretStr(""))
    store.append_page.assert_not_awaited()
    store.append_page.side_effect = OSError("db unavailable")
    replies.append(("0", httpx.Response(200, json=EXAMPLE["ok"])))
    with pytest.raises(OSError, match="db unavailable"):
        await source.sync(store, DANMAKU)
    store.append_page.assert_awaited_once()


async def test_marked_replay(tmp_path):
    event = dict(
        room_id="42",
        live_session_id="501",
        source_type="transcript",
        event_id="e",
        start_ms=1,
        end_ms=2,
        received_at_utc="2026-12-12T10:01:00.000Z",
        op="upsert",
        revision=1,
        text="Redis",
    )
    deleted = {**event, "revision": 2, "op": "delete", "text": None}
    path = tmp_path / "input.jsonl"
    store = AsyncMock()
    store.append.side_effect = [("applied", 1), ("duplicate", 1), ("applied", 2), ("stale", 2)]
    path.write_text(
        "\n".join(
            json.dumps({"origin": "replay", "event": e}) for e in [event, event, deleted, event]
        ),
        encoding="utf-8",
    )
    assert await replay_file(store, TRANSCRIPT, path) == 2
    assert store.append.await_count == 4
    store.append_page.assert_not_awaited()
    with pytest.raises(ValueError):
        await replay_file(store, DANMAKU, path)
    path.write_text(json.dumps(event), encoding="utf-8")
    with pytest.raises(ValueError):
        await replay_file(store, TRANSCRIPT, path)


async def test_sqlite_resume_late_commit_and_reconcile(feed, tmp_path):
    source, replies = feed
    url = f"sqlite+aiosqlite:///{(tmp_path / 'replay.db').as_posix()}"
    engine = create_async_engine(url)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(metadata.create_all)
        store = SqlEventStore(engine, clock=lambda: AS_OF)
        replies.extend(
            [
                ("0", httpx.Response(200, json=EXAMPLE["ok"])),
                ("9001", httpx.Response(503)),
            ]
        )
        with pytest.raises(httpx.HTTPStatusError):
            await source.sync(store, ACTIVE, limit=1)
        assert await store.source_cursor(ACTIVE) == "9001"
    finally:
        await engine.dispose()

    engine = create_async_engine(url)
    try:
        store = SqlEventStore(engine, clock=lambda: AS_OF)
        base = EXAMPLE["last"]["data"]

        def page(ids, *, conflict=False):
            items = [{**base["items"][0], "message_id": str(n)} for n in ids]
            if conflict:
                items[-1]["text"] = "changed"
            data = {**base, "items": items, "next_after_id": str(ids[-1])}
            return httpx.Response(200, json={"success": True, "data": data})

        # Replaying 9001 with a changed payload rolls back the preceding late 9000.
        replies.append(("8901", page([9000, 9001], conflict=True)))
        with pytest.raises(ValueError, match="conflict"):
            await source.sync(store, ACTIVE)
        assert (await store.version(ACTIVE)).change_seq == 1
        assert await store.source_cursor(ACTIVE) == "9001"
        replies.append(("8901", page([9000, 9001, 9002])))
        assert await source.sync(store, ACTIVE) == "partial"
        assert (await store.version(ACTIVE)).change_seq == 3
        # Only the closing pass can recover 8000 outside the active overlap.
        replies.append(("0", page([8000, 9000, 9001, 9002])))
        assert await source.sync(store, DANMAKU) == "partial"
        assert await store.source_cursor(DANMAKU) == "9002"
        records = await store.range(SCOPE, DANMAKU, None, 100)
        assert records.version.change_seq == 4
        assert {e.event_id for e in records.items} == {"8000", "9000", "9001", "9002"}
        assert records.coverage.missing
    finally:
        await engine.dispose()
