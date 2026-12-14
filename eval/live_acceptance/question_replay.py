"""Compare QA evidence paths on the same synthetic replay, without network or model weights."""

import argparse
import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from sqlalchemy.ext.asyncio import create_async_engine

from app.live.contracts import (
    AccessScope,
    Budget,
    EvidencePage,
    IndexHit,
    IndexResult,
    Limits,
    LiveContext,
    LiveEvent,
    Mode,
    SearchSpec,
    Target,
    TaskSpec,
)
from app.live.indexing import chunks_for
from app.live.orchestration.budget import BudgetLimits, SharedBudget
from app.live.qa import QuestionHandler
from app.live.retrieval import LiveRetrieval
from app.live.storage import SqlEventStore, metadata
from app.providers.base import LLMProvider, LLMResponse
from app.providers.fake import OfflineLLMProvider

NOW = datetime(2026, 12, 13, tzinfo=UTC)
TRANSCRIPT = Target(
    room_id="42",
    live_session_id="501",
    source_type="transcript",
    from_ms=0,
    to_ms=600_000,
    started_at_utc=NOW - timedelta(minutes=10),
    ended_at_utc=NOW,
)
DANMAKU = TRANSCRIPT.model_copy(update={"source_type": "danmaku"})
BOTH = (DANMAKU, TRANSCRIPT)
EARLY = TRANSCRIPT.model_copy(update={"to_ms": 470_000})


def event(key: str, start: int, body: str, target: Target = TRANSCRIPT) -> LiveEvent:
    return LiveEvent(
        **target.model_dump(include={"room_id", "live_session_id", "source_type"}),
        event_id=key,
        start_ms=start,
        end_ms=start + 1200,
        revision=1,
        op="upsert",
        text=body,
        received_at_utc=NOW,
    )


WITHDRAWN = event("8", 536_000, "撤回关键词")
EVENTS = (
    event("1", 355_000, "高峰期可以对热点键启用请求合并"),
    event("2", 421_000, "内存满了以后先淘汰最久未访问的数据"),
    event("3", 474_000, "这里的访问量很小"),
    event("4", 480_000, "所以我不推荐默认开启 Redis"),
    event("5", 486_000, "大家问的是机器成本", DANMAKU),
    event("6", 489_000, "哈哈哈", DANMAKU),
    event("7", 525_000, "先用默认时间再调整画面清晰度"),
    WITHDRAWN,
)


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    gold: tuple[str, ...]
    targets: tuple[Target, ...] = (TRANSCRIPT,)
    rewrite: str | None = None
    around: bool = False


CASES = (
    Case("synonym_eviction", "记忆体逐出", ("2",), rewrite="淘汰"),
    Case("synonym_coalescing", "consolidate", ("1",), rewrite="请求合并"),
    Case("exact_time", "主播何时提到 Redis", ("4",)),
    Case("explicit_anchor", "主播第 480 秒为什么不推荐 Redis", ("3", "4")),
    Case("two_sources", "为什么不推荐「Redis」", ("3", "4", "5"), BOTH, around=True),
    Case("reaction_anchor", "主播刚才为什么突然笑了", ("3", "4", "6"), BOTH),
    Case("no_transcript", "主播何时提到 Redis", (), (DANMAKU,)),
    Case("unknown_topic", "主播何时提到 Neptune", ()),
    Case("past_grant", "主播第 480 秒为什么不推荐 Redis", (), (EARLY,)),
    Case("withdrawn", "主播何时提到「撤回关键词」", ()),
)


class FixtureIndex:
    """Expose one stale point and otherwise let the real SQL lexical search serve evidence."""

    async def upsert(self, *args) -> None:
        raise NotImplementedError

    async def retire(self, *args) -> None:
        raise NotImplementedError

    async def search(
        self,
        scope: AccessScope,
        targets: tuple[Target, ...],
        query: str,
        mode: Mode,
        limits: Limits,
    ) -> IndexResult:
        if query == "撤回关键词":
            hit = IndexHit(chunk=chunks_for(WITHDRAWN)[0], rank=1, score=1.0)
            return IndexResult(items=(hit,), channels=("keyword",), fusion="none", status="ok")
        return IndexResult(items=(), channels=(), fusion="none", status="empty")


class ScriptedModel(OfflineLLMProvider):
    """Deliver a predetermined follow-up and let answer generation fall back to excerpts."""

    def __init__(self, case: Case) -> None:
        self.case = case
        self.planner_calls = 0

    async def generate(self, messages: list[dict[str, str]], **kwargs) -> LLMResponse:
        payload = json.loads(messages[1]["content"])
        if "previous" not in payload:
            return LLMResponse("{}")
        self.planner_calls += 1
        if self.case.rewrite:
            action = {"operation": "keyword", "target": 0, "query": self.case.rewrite}
        elif self.case.around:
            anchor = next(
                (key for key, item in payload["evidence"].items() if "Redis" in item["text"]), None
            )
            action = {"operation": "around", "target": 0, "anchor": anchor}
        else:
            action = {}
        return LLMResponse(json.dumps(action, ensure_ascii=False))


class ObservedRetrieval(LiveRetrieval):
    def __init__(self, store: SqlEventStore) -> None:
        super().__init__(store, FixtureIndex(), clock=lambda: NOW)
        self.observations: list[tuple[str, list[str]]] = []

    async def search(self, scope: AccessScope, spec: SearchSpec, budget: Budget) -> EvidencePage:
        page = await super().search(scope, spec, budget)
        self.observations.append((spec.operation, [item.event_id for item in page.items]))
        return page


async def run_case(
    store: SqlEventStore, case: Case, scripted: bool, *, provider: LLMProvider | None = None
) -> dict:
    scope = AccessScope(
        principal_id="17",
        authz_version="replay",
        ranges=case.targets,
        expires_at_utc=NOW + timedelta(minutes=1),
    )
    context = LiveContext(
        trace_id=case.name, scope=scope, as_of=NOW, targets=case.targets, timezone="Asia/Shanghai"
    )
    task = TaskSpec(task_id="q", capability="qa", targets=case.targets, goal=case.question)
    retrieval = ObservedRetrieval(store)
    model = ScriptedModel(case) if scripted else None
    budget = SharedBudget(BudgetLimits())
    handler = QuestionHandler(retrieval, store, provider if provider is not None else model)
    start = perf_counter()
    result = await handler(task, context, (), budget)
    elapsed = (perf_counter() - start) * 1000
    gold = set(case.gold)
    citations = {c.event_id: c for c in result.evidence_refs}
    expected = {event.event_id: event for event in EVENTS if event != WITHDRAWN}
    fields = {
        "room_id",
        "live_session_id",
        "source_type",
        "event_id",
        "revision",
        "start_ms",
        "end_ms",
    }
    valid = all(
        citation.event_id in expected
        and citation.model_dump(include=fields)
        == expected[citation.event_id].model_dump(include=fields)
        and any(
            citation.source_type == target.source_type
            and target.from_ms <= citation.start_ms < citation.end_ms <= target.to_ms
            for target in case.targets
        )
        for citation in result.evidence_refs
    )
    first = set(retrieval.observations[0][1]) if retrieval.observations else set()
    return {
        "name": case.name,
        "answer": getattr(result.typed_output, "text", None),
        "warnings": list(result.warnings),
        "gold": sorted(gold),
        "citations": sorted(citations),
        "valid_citation_fields": valid,
        "exact": valid
        and gold == set(citations)
        and (bool(gold) or result.error_code == "insufficient_evidence"),
        "additional_gold_cited": sorted((gold & citations.keys()) - first),
        "observations": retrieval.observations,
        "planner_calls": model.planner_calls if model else 0,
        "model_calls": budget.usage().model_calls,
        "tool_calls": budget.usage().tool_calls,
        "error": result.error_code,
        "elapsed_ms": elapsed,
    }


async def replay(db_path: Path, repeats: int, scripted: bool) -> dict:
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(metadata.create_all)
        store = SqlEventStore(engine, clock=lambda: NOW)
        for target in BOTH:
            events = tuple(e for e in EVENTS if e.source_type == target.source_type)
            await store.append_page(target, events, events[-1].event_id, complete=True)
        await store.append(
            WITHDRAWN.model_copy(update={"revision": 2, "op": "delete", "text": None})
        )
        results = []
        for case in CASES:
            await run_case(store, case, scripted)
            runs = [await run_case(store, case, scripted) for _ in range(repeats)]
            times = sorted(run.pop("elapsed_ms") for run in runs)
            if any(run != runs[0] for run in runs):
                raise RuntimeError(f"non-deterministic outcomes in {case.name}")
            results.append(
                {
                    **runs[0],
                    "p50_ms": round(median(times), 2),
                    "p95_ms": round(times[ceil(0.95 * repeats) - 1], 2),
                }
            )
        return {"scripted": scripted, "repeats": repeats, "cases": results}
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--offline", action="store_true", help="Disable the scripted planner.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    with TemporaryDirectory() as directory:
        result = asyncio.run(replay(Path(directory) / "replay.db", args.repeats, not args.offline))
    print(json.dumps(result, indent=2, ensure_ascii=False))
