"""Offline K sensitivity check using scripted index order and synthetic relevance.

Run via python -m eval.live_acceptance.candidate_limits. No model or network.
Measures SQL verification and candidate handling, not production search quality.
"""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from time import perf_counter

from sqlalchemy.ext.asyncio import create_async_engine

from app.live.contracts import (
    AccessScope,
    IndexHit,
    IndexResult,
    Limits,
    LiveEvent,
    SearchSpec,
    Source,
    Target,
)
from app.live.indexing import chunks_for
from app.live.orchestration.budget import BudgetLimits, SharedBudget
from app.live.retrieval import LiveRetrieval
from app.live.storage import SqlEventStore, metadata

NOW = datetime(2026, 12, 13, tzinfo=UTC)
GOLD = {"2", "12", "24"}
SOURCE = Source(room_id="42", live_session_id="501", source_type="danmaku").model_dump()
TARGET = Target(
    **SOURCE,
    from_ms=0,
    to_ms=60000,
    started_at_utc=NOW - timedelta(hours=1),
    ended_at_utc=NOW - timedelta(minutes=59),
)
SCOPE = AccessScope(
    principal_id="17",
    authz_version="v1",
    ranges=(TARGET,),
    expires_at_utc=NOW + timedelta(minutes=1),
)


class FixedRanking:
    def __init__(self, events):
        self.hits = tuple(
            IndexHit(chunk=chunks_for(e)[0], rank=i, score=1 / i) for i, e in enumerate(events, 1)
        )

    async def upsert(self, chunk, vector, index_version):
        raise NotImplementedError

    async def retire(self, chunk, index_version):
        raise NotImplementedError

    async def search(self, scope, filters, query, mode, limits):
        return IndexResult(
            items=self.hits[: limits.fusion_k],
            channels=("keyword", "dense"),
            fusion="server_rrf",
            status="ok",
        )


class ScriptedReranker:
    pairs = 0

    async def rerank(self, query, documents, *, top_n):
        self.pairs = len(documents)
        scored = [(i, float(text.endswith(" relevant"))) for i, text in enumerate(documents)]
        return sorted(scored, key=lambda pair: -pair[1])[:top_n]


async def main():
    engine = create_async_engine("sqlite+aiosqlite://")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(metadata.create_all)
        store = SqlEventStore(engine, clock=lambda: NOW)
        events = tuple(
            LiveEvent(
                **SOURCE,
                event_id=str(i),
                revision=1,
                start_ms=i,
                end_ms=i + 1,
                received_at_utc=NOW,
                op="upsert",
                text=f"sample {i}" + (" relevant" if str(i) in GOLD else ""),
            )
            for i in range(1, 51)
        )
        await store.append_page(TARGET, events, "50", complete=True)
        index = FixedRanking(events)
        assert await store.ack("index", TARGET, len(events), 0)
        ranker = ScriptedReranker()
        retrieval = LiveRetrieval(store, index, ranker, clock=lambda: NOW)
        for k, fused in [(8, 8), (50, 30)]:
            limits = Limits(sparse_k=k, dense_k=k, fusion_k=fused, rerank_n=5)
            spec = SearchSpec(operation="hybrid", targets=(TARGET,), query="sample", limits=limits)
            p95 = []
            for _ in range(3):
                times = []
                for _ in range(101):
                    start = perf_counter()
                    page = await retrieval.search(SCOPE, spec, SharedBudget(BudgetLimits()))
                    times.append((perf_counter() - start) * 1000)
                    if page.status != "ok" or ranker.pairs != fused:
                        raise RuntimeError("unexpected coverage or reranking cost")
                p95.append(round(sorted(times[1:])[94], 2))
            ids = [e.event_id for e in page.items]
            print(
                json.dumps(
                    dict(
                        k=k,
                        fusion_k=fused,
                        pairs=ranker.pairs,
                        top5=ids,
                        candidate_gold=len(GOLD.intersection(e.event_id for e in events[:fused])),
                        final_gold=len(GOLD.intersection(ids)),
                        gold=len(GOLD),
                        p95_ms=p95,
                    )
                )
            )
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
