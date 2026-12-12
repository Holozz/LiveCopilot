"""T00 withdrawal replay across SQL, index, retrieval and read-only analysis.

Only the embedding and Qdrant transport are synthetic. No deployed model, network
access or external credentials. Rankings here are not retrieval quality evidence.
"""

import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from app.live.analysis import AnalysisHandler, WindowConsumer
from app.live.context import LiveContextProvider
from app.live.contracts import Limits, LiveEvent, LiveRequest, SearchSpec
from app.live.index import QdrantIndex
from app.live.indexing import IndexConsumer
from app.live.orchestration import LiveGraph
from app.live.orchestration.budget import BudgetLimits, SharedBudget
from app.live.retrieval import LiveRetrieval
from app.live.storage import SqlEventStore, metadata
from app.providers.fake import OfflineLLMProvider
from tests.live.shared.fakes import AS_OF, CONTEXT, DANMAKU, SCOPE, TRANSCRIPT, Clock
from tests.live.t06.test_index import Server

DATA = json.loads(
    (Path(__file__).parents[3] / "eval/live_baseline/replay.json").read_text(encoding="utf-8")
)


class Embedding:
    model = "test-bge"
    dim = 2

    async def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


def message(key):
    return LiveEvent(room_id="42", **DATA["events"][key])


@pytest.fixture
async def projection(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path/'projection.db'}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(metadata.create_all)
        yield SqlEventStore(engine, clock=Clock().now)
    finally:
        await engine.dispose()


async def test_withdrawal_across_consumers(projection):
    store = projection
    case = next(c for c in DATA["cases"] if c["case_id"] == "retracted")
    names = DATA["sequences"][case["sequence"]]
    await store.append_page(DANMAKU, tuple(message(k) for k in names[:3]), "9002", complete=True)
    assert (await store.version(DANMAKU)).change_seq == 2

    windows = WindowConsumer(store, SCOPE, DANMAKU)
    target = windows.target
    ctx = CONTEXT.model_copy(update={"targets": (target,)})
    graph = LiveGraph(OfflineLLMProvider())
    handler = AnalysisHandler(store)
    req = LiveRequest.model_validate(case["request"])

    async def read_analysis():
        return await graph.run(ctx, req, {"analysis": handler})

    async def refresh():
        progress = await store.progress("analysis", DANMAKU)
        version = await store.version(DANMAKU)
        changes = await store.changes("analysis", DANMAKU, progress, 100)
        through = await windows.process(changes, version, progress)
        assert await store.ack("analysis", DANMAKU, through, progress)

    await refresh()
    assert (await read_analysis()).results[0].typed_output.message_count == 2
    assert (await store.version(DANMAKU)).indexed_through == 0

    server = Server()
    async with httpx.AsyncClient(
        base_url="http://mock", transport=httpx.MockTransport(server.respond)
    ) as client:
        embedding = Embedding()
        index = QdrantIndex(
            client, embedding, model=embedding.model, index_version="v1", clock=Clock().now
        )
        await index.initialize(create=True)
        writer = IndexConsumer(store, index, embedding, model=embedding.model, index_version="v1")
        reader = LiveRetrieval(store, index, clock=Clock().now)
        spec = SearchSpec(
            operation="hybrid",
            targets=(target,),
            query="Redis",
            limits=Limits(sparse_k=50, dense_k=50, fusion_k=30, rerank_n=5),
        )

        async def ids():
            page = await reader.search(SCOPE, spec, SharedBudget(BudgetLimits()))
            return sorted(e.event_id for e in page.items)

        assert await writer.run_once(DANMAKU) == 2
        assert len(server.points) == 2
        assert await ids() == ["9001", "9002"]
        for name in names[3:]:
            await store.append(message(name))
        # The remote index still has both records. No stale evidence may escape.
        assert len(server.points) == 2
        assert await ids() == ["9001"]
        assert (await read_analysis()).status == "unavailable"
        await refresh()
        result = await read_analysis()
        assert result.results[0].typed_output.message_count == case["expected"]["count"]
        assert [c.event_id for c in result.citations] == ["9001"]
        assert await writer.backlog(DANMAKU) == 1
        assert await writer.run_once(DANMAKU) == 3
        assert len(server.points) == 1
        assert await ids() == ["9001"]
        assert await writer.backlog(DANMAKU) == 0


@pytest.mark.parametrize("case_id", ["recent", "clipped"])
async def test_paginated_transcript_from_request_to_evidence(projection, case_id):
    case = next(c for c in DATA["cases"] if c["case_id"] == case_id)
    request = LiveRequest.model_validate(case["request"])
    grant = TRANSCRIPT.model_copy(update={"from_ms": 300000 if case_id == "clipped" else 0})
    scope = SCOPE.model_copy(update={"ranges": (grant,)})
    provider = LiveContextProvider(AsyncMock(return_value=scope), clock=Clock().now)
    ctx = await provider.resolve("17", request, AS_OF, trace_id="transcript")
    for name in DATA["sequences"][case["sequence"]]:
        raw = DATA["events"][name]
        room_id = DATA["sessions"][raw["live_session_id"]]["room_id"]
        await projection.append(LiveEvent(room_id=room_id, **raw))
    reader = LiveRetrieval(projection, clock=Clock().now)
    budget = SharedBudget(BudgetLimits())
    spec = SearchSpec(operation="range", targets=ctx.targets, page_size=1)
    texts = []
    while True:
        page = await reader.search(ctx.scope, spec, budget)
        texts.extend(e.text for e in page.items)
        if not page.next_cursor:
            break
        spec = spec.model_copy(update={"cursor": page.next_cursor})
    assert texts == [DATA["events"][name]["text"] for name in case["expected"]["allow"]]
    assert budget.usage().model_calls == 0
