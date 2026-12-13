"""Wire tests. No network, Qdrant server, or model weights required."""

import json
from unittest.mock import AsyncMock

import httpx
import pytest

from app.live.contracts import EventRef, Limits, LiveChunk
from app.live.index import QdrantIndex
from tests.live.shared.fakes import DANMAKU, SCOPE, Clock

LIMITS = Limits(sparse_k=5, dense_k=6, fusion_k=3, rerank_n=2)
VECTOR = (1.0, 0.0)
SOURCE = dict(room_id="42", live_session_id="501", source_type="danmaku")
CHUNK = LiveChunk(
    **SOURCE,
    chunk_id="a",
    chunk_revision=1,
    start_ms=10,
    end_ms=20,
    text="Redis",
    events=(EventRef(**SOURCE, event_id="9", revision=1),),
    rule_version="r1",
)


class Server:
    def __init__(self):
        self.info = None
        self.points = {}
        self.requests = []
        self.errors = []
        self.write_status = "completed"

    def respond(self, request):
        body = json.loads(request.content) if request.content else None
        path = request.url.path
        assert path.startswith("/collections/livecopilot_chunks_v1")
        self.requests.append((request.method, path, body))
        result = {"status": self.write_status}
        if request.method == "GET":
            if self.info is None:
                return httpx.Response(404)
            result = self.info
        elif path.endswith("/index"):
            field = body["field_schema"]
            self.info["payload_schema"][body["field_name"]] = (
                {"data_type": field}
                if isinstance(field, str)
                else {"data_type": "text", "params": field}
            )
        elif path.endswith("/points/query"):
            if self.errors:
                raise self.errors.pop()
            result = {
                "points": [
                    {"id": i, "payload": p["payload"], "score": 0.5} for i, p in self.points.items()
                ]
            }
        elif path.endswith("/points"):
            assert request.url.params["wait"] == "true"
            for point in body["points"]:
                self.points[point["id"]] = point
        elif path.endswith("/points/delete"):
            assert request.url.params["wait"] == "true"
            for key in body["points"]:
                self.points.pop(key, None)
        else:
            self.info = {
                "config": {"params": {"vectors": body["vectors"]}, "metadata": body["metadata"]},
                "payload_schema": {},
            }
        return httpx.Response(200, json={"status": "ok", "result": result})


@pytest.fixture
async def env():
    server = Server()
    clock = Clock()
    embed = AsyncMock(dim=2)
    embed.embed.return_value = [list(VECTOR)]
    async with httpx.AsyncClient(
        base_url="http://mock", transport=httpx.MockTransport(server.respond)
    ) as client:
        idx = QdrantIndex(client, embed, model="test-bge", index_version="v1", clock=clock.now)
        with pytest.raises(httpx.HTTPStatusError):
            await idx.initialize()
        assert server.info is None
        await idx.initialize(create=True)
        yield idx, server, embed, clock


async def search(idx, mode="hybrid", filters=(DANMAKU,)):
    return await idx.search(SCOPE, filters, "Redis", mode, LIMITS)


async def test_versions_and_dual_filter(env):
    idx, server, _, _ = env
    await idx.upsert(CHUNK, VECTOR, "v1")
    await idx.upsert(CHUNK, VECTOR, "v1")
    revised = CHUNK.model_copy(update={"chunk_revision": 2})
    await idx.upsert(revised, VECTOR, "v1")
    assert len(server.points) == 2
    await idx.retire(CHUNK, "v1")
    await idx.retire(CHUNK, "v1")
    assert len(server.points) == 1
    target = DANMAKU.model_copy(update={"from_ms": 15, "to_ms": 100})
    result = await search(idx, filters=(target, SCOPE.ranges[1]))
    assert result.items[0].chunk == revised
    assert result.channels == ("keyword", "dense") and result.fusion == "server_rrf"
    body = server.requests[-1][2]
    assert body["query"] == {"rrf": {"k": 2}} and body["limit"] == 3
    kw, dense = body["prefetch"]
    assert kw["limit"] == 5 and dense["limit"] == 6
    assert kw["using"] == "text" and dense["using"] == "dense"
    assert kw["filter"] == dense["filter"]
    groups = kw["filter"]["should"]
    assert len(groups) == 2
    assert groups[0]["must"][-2:] == [
        {"key": "start_ms", "range": {"gte": 0, "lt": 100}},
        {"key": "end_ms", "range": {"gt": 15, "lte": 600000}},
    ]
    assert (await search(idx, "dense")).channels == ("dense",)
    assert (await search(idx, "keyword")).channels == ("keyword",)


@pytest.mark.parametrize(
    "key", ["metadata", "size", "distance", "tokenizer", "scoring", "source_type"]
)
async def test_schema_mismatch(env, key):
    idx, server, _, _ = env
    config = server.info["config"]
    schema = server.info["payload_schema"]
    if key == "metadata":
        config["metadata"]["model"] = "other"
    elif key in ("size", "distance"):
        config["params"]["vectors"]["dense"][key] = "wrong"
    elif key == "source_type":
        schema.pop(key)
    else:
        schema["text"]["params"][key] = None
    with pytest.raises(ValueError):
        await idx.initialize(create=True)
    assert server.requests[-1][0] == "GET"
    assert (await search(idx)).status == "unavailable"


async def test_scope_before_and_after(env):
    idx, server, embed, clock = env
    bad = DANMAKU.model_copy(update={"room_id": "7"})
    with pytest.raises(PermissionError):
        await search(idx, filters=(DANMAKU, bad))
    embed.embed.assert_not_called()
    other = CHUNK.model_copy(
        update={"room_id": "7", "events": (CHUNK.events[0].model_copy(update={"room_id": "7"}),)}
    )
    await idx.upsert(other, VECTOR, "v1")
    assert (await search(idx)).status == "unavailable"
    clock.advance(60)
    with pytest.raises(PermissionError):
        await search(idx)


async def test_cross_boundary_and_tie_order(env):
    idx, server, _, _ = env
    for key in ("z", "a"):
        await idx.upsert(CHUNK.model_copy(update={"chunk_id": key}), VECTOR, "v1")
    hits = (await search(idx)).items
    assert [(h.chunk.chunk_id, h.rank) for h in hits] == [("z", 1), ("a", 2)]
    narrowed = DANMAKU.model_copy(update={"from_ms": 15})
    scope = SCOPE.model_copy(update={"ranges": (narrowed,)})
    # Both chunks overlap, but neither is fully inside the new grant. Reject a faulty backend.
    result = await idx.search(scope, (narrowed,), "Redis", "hybrid", LIMITS)
    assert not result.items and result.status == "unavailable"
    predicates = server.requests[-1][2]["prefetch"][0]["filter"]["should"][0]["must"]
    assert predicates[-2]["range"]["gte"] == 15


async def test_bad_writes(env):
    idx, server, _, _ = env
    count = len(server.requests)
    for vector in ((1.0,), (0.0, 0.0), (1.0, float("nan"))):
        with pytest.raises(ValueError):
            await idx.upsert(CHUNK, vector, "v1")
    with pytest.raises(ValueError):
        await idx.upsert(CHUNK, VECTOR, "v2")
    with pytest.raises(ValueError):
        await idx.upsert(CHUNK.model_copy(update={"room_id": "7"}), VECTOR, "v1")
    assert len(server.requests) == count
    server.write_status = "acknowledged"
    with pytest.raises(RuntimeError):
        await idx.upsert(CHUNK, VECTOR, "v1")


async def test_failure_and_approved_retry(env):
    idx, server, embed, _ = env
    assert (await search(idx)).status == "empty"
    server.errors = [httpx.ReadTimeout("timeout")]
    failed = await search(idx)
    assert (
        failed.status == "unavailable" and not failed.channels and failed.warnings == ("timeout",)
    )
    embed.embed.side_effect = RuntimeError()
    assert (await search(idx)).status == "unavailable"
    retry = AsyncMock(return_value="keyword")
    idx.approve_retry = retry
    partial = await search(idx)
    assert (
        partial.status == "partial"
        and partial.channels == ("keyword",)
        and partial.fusion == "none"
    )
    retry.assert_awaited_once_with("embedding_failed")
    embed.embed.side_effect = None
    server.errors = [httpx.ConnectError("offline")]
    retry.return_value = "dense"
    assert (await search(idx)).channels == ("dense",)
    retry.assert_awaited_with("query_failed")
    assert server.requests[-2][2]["prefetch"][1]["filter"] == server.requests[-1][2]["filter"]
    server.errors = [httpx.ConnectError("offline")] * 2
    assert (await search(idx)).status == "unavailable"
    assert retry.await_count == 3
