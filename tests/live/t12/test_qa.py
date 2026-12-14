import json
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from app.live.contracts import Answer, EvidencePage, IndexResult, LiveEvent, TaskSpec
from app.live.orchestration.budget import BudgetLimits, SharedBudget
from app.live.qa import QuestionHandler
from app.live.retrieval import LiveRetrieval
from app.live.storage import SqlEventStore, metadata
from app.live.summaries import SummaryBuilder
from app.providers.base import LLMResponse
from tests.live.shared.fakes import AS_OF, CONTEXT, DANMAKU, TRANSCRIPT, Clock


def event(event_id, start, text, *, target=TRANSCRIPT, rev=1):
    return LiveEvent(
        room_id=target.room_id,
        live_session_id=target.live_session_id,
        source_type=target.source_type,
        event_id=event_id,
        revision=rev,
        start_ms=start,
        end_ms=start + 1200,
        op="upsert" if text else "delete",
        text=text,
        received_at_utc=AS_OF,
    )


@pytest.fixture
async def store(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path/'qa.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(metadata.create_all)
    try:
        yield SqlEventStore(engine, clock=Clock().now)
    finally:
        await engine.dispose()


async def run(store, goal, *, targets=(DANMAKU, TRANSCRIPT), llm=None, budget=None, retrieval=None):
    backend = retrieval or LiveRetrieval(store, clock=Clock().now)
    handler = QuestionHandler(backend, store, llm=llm)
    return await handler(
        TaskSpec(task_id="q1", capability="qa", goal=goal, targets=targets),
        CONTEXT,
        (),
        budget or SharedBudget(BudgetLimits()),
    )


async def seed(store):
    await store.append_page(
        TRANSCRIPT,
        (
            event("1", 474000, "这个服务的访问量很小。"),
            event("2", 480000, "不推荐默认开启 Redis。"),
        ),
        "2",
        complete=True,
    )
    await store.append_page(
        DANMAKU, (event("3", 485000, "Redis 好快！", target=DANMAKU),), "3", complete=True
    )


async def test_reaction_locates_nearby_transcript_without_claiming_cause(store):
    await seed(store)
    await store.append(event("4", 486000, "哈哈哈", target=DANMAKU))
    await store.append(event("5", 300000, "不相关"))
    result = await run(store, "主播刚才为什么突然笑了")
    assert {c.event_id for c in result.evidence_refs} == {"1", "2", "4"}
    assert "不足以确认原因" in result.typed_output.text
    assert "弹幕不能证明" in result.typed_output.text
    restricted = await run(store, "主播为什么突然笑了", targets=(DANMAKU,))
    assert restricted.error_code == "insufficient_evidence"


async def test_reaction_uses_attributed_extracts_even_with_model(store):
    await seed(store)
    await store.append(event("4", 486000, "哈哈哈", target=DANMAKU))
    model = AsyncMock()
    result = await run(store, "主播刚才为什么突然笑了", llm=model)
    model.generate.assert_not_awaited()
    assert "弹幕不能证明主播发笑" in result.typed_output.text
    assert {c.source_type for c in result.evidence_refs} == {"transcript", "danmaku"}


async def test_reaction_alone_does_not_answer_speaker_question(store):
    await store.append(event("4", 486000, "哈哈哈", target=DANMAKU))
    result = await run(store, "主播为什么突然笑了")
    assert result.error_code == "insufficient_evidence" and not result.evidence_refs


@pytest.mark.parametrize("published", [False, True])
async def test_closed_summary_uses_verified_sources_or_falls_back(store, published):
    await seed(store)
    if published:
        await SummaryBuilder(store).refresh(CONTEXT.scope, TRANSCRIPT)
    retrieval = AsyncMock()
    retrieval.search.side_effect = LiveRetrieval(store, clock=Clock().now).search
    handler = QuestionHandler(retrieval, store, use_summaries=True)
    result = await handler(
        TaskSpec(task_id="q", capability="qa", goal="总结主播发言", targets=(TRANSCRIPT,)),
        CONTEXT,
        (),
        SharedBudget(BudgetLimits()),
    )
    assert [c.args[1].operation for c in retrieval.search.await_args_list] == (
        ["summary"] if published else ["summary", "range"]
    )
    assert result.evidence_refs and "Redis" in result.typed_output.text


async def test_mention_time_uses_transcript_and_no_model(store):
    await seed(store)
    llm = AsyncMock()
    budget = SharedBudget(BudgetLimits())
    result = await run(store, "主播何时提到 Redis", llm=llm, budget=budget)
    assert isinstance(result.typed_output, Answer)
    assert "第 480 秒" in result.typed_output.text and "Redis" in result.typed_output.text
    assert [(c.event_id, c.source_type, c.start_ms) for c in result.evidence_refs] == [
        ("2", "transcript", 480000)
    ]
    assert llm.generate.await_count == 0 and budget.usage().tool_calls == 1


async def test_no_transcript_never_answers_from_danmaku(store):
    await seed(store)
    retrieval = AsyncMock()
    result = await run(store, "主播何时提到 Redis", targets=(DANMAKU,), retrieval=retrieval)
    assert result.error_code == "insufficient_evidence" and not result.evidence_refs
    assert "转写" in result.typed_output.gaps[0]
    retrieval.search.assert_not_awaited()


async def test_time_lookup_rejects_partial_term_and_keeps_danmaku_attribution(store):
    await store.append(event("9", 300000, "RedisLabs 命中但没有目标项。"))
    await store.append(event("10", 310000, "主播给大家打招呼。", target=DANMAKU))
    result = await run(store, "主播何时提到 Redis")
    assert result.error_code == "insufficient_evidence" and not result.evidence_refs
    danmaku = await run(store, "弹幕里何时提到“主播”")
    assert "观众弹幕" in danmaku.typed_output.text
    assert [ref.event_id for ref in danmaku.evidence_refs] == ["10"]


async def test_reason_uses_adjacent_event_without_asserting_causality(store):
    await seed(store)
    await store.append(event("4", 355000, "另一个主题"))
    await store.append(event("5", 525000, "另一个主题的后续"))
    delegate = LiveRetrieval(store, clock=Clock().now)
    retrieval = AsyncMock()
    retrieval.search.side_effect = delegate.search
    result = await run(store, "主播第 480 秒为什么不推荐默认开启 Redis？", retrieval=retrieval)
    assert isinstance(result.typed_output, Answer)
    assert (
        "访问量很小" in result.typed_output.text and "尚不足以确认原因" in result.typed_output.text
    )
    assert {c.event_id for c in result.evidence_refs} == {"1", "2"}
    calls = [args[1] for args, kwargs in retrieval.search.await_args_list]
    assert [call.operation for call in calls] == ["range", "neighbors"]
    assert calls[0].targets[0].from_ms == 480000
    assert (calls[1].targets[0].from_ms, calls[1].targets[0].to_ms) == (460000, 501200)


@pytest.mark.parametrize("tool_limit", [2, 3])
async def test_cross_source_lookup_preserves_anchor_context_under_budget(store, tool_limit):
    await seed(store)
    await store.append(event("4", 481000, "大家在追问成本。", target=DANMAKU))
    retrieval = AsyncMock()
    retrieval.search.side_effect = LiveRetrieval(store, clock=Clock().now).search
    llm = AsyncMock()

    async def response(messages, **kwargs):
        payload = json.loads(messages[1]["content"])
        anchor = next(key for key, row in payload["evidence"].items() if "不推荐" in row["text"])
        return LLMResponse(json.dumps({"operation": "around", "target": 0, "anchor": anchor}))

    llm.generate.side_effect = response
    budget = SharedBudget(BudgetLimits(models=2, tools=tool_limit))
    result = await run(
        store, "为什么不推荐默认开启 Redis？", llm=llm, retrieval=retrieval, budget=budget
    )
    first, second, third = [call.args[1] for call in retrieval.search.await_args_list]
    assert first.operation == "hybrid"
    assert second.operation == "neighbors" and second.targets[0].source_type == "transcript"
    assert third.operation == "range" and len(third.targets) == 1
    window = third.targets[0]
    assert window.source_type == "danmaku" and window.from_ms == 460000 and window.to_ms == 500001
    refs = {(c.source_type, c.event_id) for c in result.evidence_refs}
    assert refs >= {("transcript", "1"), ("transcript", "2")}
    assert (("danmaku", "4") in refs) == (tool_limit == 3)
    assert ("budget_exhausted" in result.warnings) == (tool_limit == 2)
    assert budget.usage().model_calls == 1 and budget.usage().tool_calls == tool_limit


async def test_empty_ranked_observation_can_use_model_rewrite(store):
    await seed(store)
    index = AsyncMock()
    index.search.return_value = IndexResult(items=(), channels=(), fusion="none", status="empty")
    retrieval = AsyncMock()
    retrieval.search.side_effect = LiveRetrieval(store, index, clock=Clock().now).search
    llm = AsyncMock()
    llm.generate.return_value = LLMResponse('{"operation":"keyword","target":0,"query":"Redis"}')
    result = await run(
        store,
        "frobnication",
        targets=(TRANSCRIPT,),
        llm=llm,
        retrieval=retrieval,
        budget=SharedBudget(BudgetLimits(models=2, tools=2)),
    )
    calls = [call.args[1] for call in retrieval.search.await_args_list]
    assert [(spec.operation, spec.query) for spec in calls] == [
        ("hybrid", "frobnication"),
        ("keyword", "Redis"),
    ]
    assert all(spec.targets == (TRANSCRIPT,) for spec in calls)
    assert [ref.event_id for ref in result.evidence_refs] == ["2"]
    assert llm.generate.await_count == 1


@pytest.mark.parametrize("budget_available", [True, False])
async def test_untrusted_plan_or_no_model_budget_keeps_authorized_fallback(store, budget_available):
    await seed(store)
    retrieval = AsyncMock()
    retrieval.search.side_effect = LiveRetrieval(store, clock=Clock().now).search
    llm = AsyncMock()
    llm.generate.return_value = LLMResponse('{"operation":"keyword","target":1,"query":"Redis"}')
    result = await run(
        store,
        "主播为什么不推荐默认开启 Redis？",
        llm=llm,
        retrieval=retrieval,
        budget=SharedBudget(BudgetLimits(models=2 if budget_available else 1)),
    )
    calls = [call.args[1] for call in retrieval.search.await_args_list]
    assert [spec.operation for spec in calls] == ["hybrid", "neighbors"]
    assert calls[0].targets == (TRANSCRIPT,)
    assert calls[1].targets == (TRANSCRIPT.model_copy(update={"from_ms": 460000, "to_ms": 501200}),)
    assert {c.event_id for c in result.evidence_refs} == {"1", "2"}
    assert llm.generate.await_count == int(budget_available)


async def test_single_rewrite_replaces_claims_and_citations(store):
    await seed(store)
    llm = AsyncMock()
    rounds = []

    async def response(messages, **kwargs):
        payload = json.loads(messages[1]["content"])
        rounds.append(payload)
        if len(rounds) == 2:
            return LLMResponse('{"supported":false}')
        if len(rounds) == 4:
            return LLMResponse('{"supported":true}')
        evidence = payload["evidence"]
        wanted = "不推荐" if len(rounds) == 3 else "访问量"
        evidence_id = next(key for key, item in evidence.items() if wanted in item["text"])
        statement = "主播明确表示不推荐默认开启 Redis。" if len(rounds) == 3 else "错误归因"
        return LLMResponse(
            json.dumps({"claims": [{"text": statement, "evidence_ids": [evidence_id]}]})
        )

    llm.generate.side_effect = response
    result = await run(store, "总结主播发言", llm=llm)
    assert isinstance(result.typed_output, Answer) and result.status == "ok"
    assert "错误归因" not in result.typed_output.text
    assert len(rounds) == 4 and [c.event_id for c in result.evidence_refs] == ["2"]
    assert result.typed_output.claims[0].evidence_ids == (result.evidence_refs[0].evidence_id,)


async def test_withdrawal_between_generation_and_verify(store):
    await seed(store)
    llm = AsyncMock()

    async def response(messages, **kwargs):
        payload = json.loads(messages[1]["content"])
        if "question" not in payload:
            await store.append(event("2", 480000, None, rev=2))
            return LLMResponse('{"supported":true}')
        evidence = payload["evidence"]
        key = next(key for key, item in evidence.items() if "Redis" in item["text"])
        return LLMResponse(json.dumps({"claims": [{"text": "旧的结论", "evidence_ids": [key]}]}))

    llm.generate.side_effect = response
    result = await run(store, "总结主播发言", llm=llm)
    assert isinstance(result.typed_output, Answer)
    assert "旧的结论" not in result.typed_output.text and "Redis" not in result.typed_output.text
    assert "stale_evidence" in result.warnings and len(result.evidence_refs) == 1
    assert result.evidence_refs[0].event_id == "1"


async def test_budget_and_unavailable_judge_fall_back_to_quotes(store):
    await seed(store)
    llm = AsyncMock()
    exhausted = SharedBudget(BudgetLimits(models=1))
    result = await run(store, "总结主播发言", llm=llm, budget=exhausted)
    assert "不推荐默认开启 Redis" in result.typed_output.text
    llm.generate.assert_not_awaited()

    async def response(messages, **kwargs):
        payload = json.loads(messages[1]["content"])
        if "claims" in payload:
            raise OSError("scorer unavailable")
        return LLMResponse(
            json.dumps(
                {
                    "claims": [
                        {
                            "text": "不应发布的内容",
                            "evidence_ids": [next(iter(payload["evidence"]))],
                        }
                    ]
                }
            )
        )

    llm.generate.side_effect = response
    result = await run(store, "总结主播发言", llm=llm)
    assert "不应发布的内容" not in result.typed_output.text
    assert "degraded" in result.warnings and len(result.evidence_refs) == 2


async def test_repeated_cursor_stops_with_partial_evidence(store):
    retrieval = AsyncMock()
    retrieval.search.return_value = EvidencePage(
        items=(), coverage=(), next_cursor="same", status="partial", versions=()
    )
    result = await run(store, "总结转写", targets=(TRANSCRIPT,), retrieval=retrieval)
    assert retrieval.search.await_count == 2
    assert "partial_coverage" in result.warnings and result.error_code == "insufficient_evidence"


async def test_recent_sessions_keep_same_event_id_separate(store):
    prior = TRANSCRIPT.model_copy(update={"live_session_id": "500"})
    await store.append(event("2", 480000, "建议针对热点开启 Redis。", target=prior))
    await store.append(event("2", 480000, "不推荐默认开启 Redis。"))
    ctx = CONTEXT.model_copy(
        update={
            "targets": (prior, TRANSCRIPT),
            "scope": CONTEXT.scope.model_copy(update={"ranges": (prior, TRANSCRIPT)}),
        }
    )
    handler = QuestionHandler(LiveRetrieval(store, clock=Clock().now), store)
    result = await handler(
        TaskSpec(
            task_id="q1", capability="qa", goal="分别总结两场对 Redis 的建议", targets=ctx.targets
        ),
        ctx,
        (),
        SharedBudget(BudgetLimits()),
    )
    assert {(r.live_session_id, r.event_id) for r in result.evidence_refs} == {
        ("500", "2"),
        ("501", "2"),
    }
    assert len({r.evidence_id for r in result.evidence_refs}) == 2
    assert "场次 500" in result.typed_output.text and "场次 501" in result.typed_output.text


async def test_unexplained_laughter_keeps_only_observed_context(store):
    await store.append(event("10", 470000, "观众都笑了。", target=DANMAKU))
    llm = AsyncMock()
    result = await run(store, "为什么突然笑了", targets=(DANMAKU,), llm=llm)
    assert isinstance(result.typed_output, Answer)
    assert "观众弹幕" in result.typed_output.text
    assert "不足以确认原因" in result.typed_output.text
    llm.generate.assert_not_awaited()


@pytest.mark.parametrize(
    "limits", [BudgetLimits(tokens=2000), BudgetLimits(model_context_tokens=1488)]
)
async def test_composition_keeps_whole_evidence_within_available_budget(store, limits):
    await store.append_page(
        TRANSCRIPT,
        (
            event("1", 474000, "不推荐默认开启 Redis。"),
            event("2", 480000, "长转写内容" * 120),
        ),
        "2",
        complete=True,
    )
    llm = AsyncMock()

    async def generate(messages, **kwargs):
        payload = json.loads(messages[-1]["content"])
        evidence = payload["evidence"]
        assert [row["text"] for row in evidence.values()] == ["不推荐默认开启 Redis。"]
        if "claims" in payload:
            return LLMResponse('{"supported":true}')
        return LLMResponse(
            json.dumps(
                {"claims": [{"text": "不推荐默认开启 Redis。", "evidence_ids": list(evidence)}]}
            )
        )

    llm.generate.side_effect = generate
    result = await run(store, "总结主播发言", llm=llm, budget=SharedBudget(limits))
    assert llm.generate.await_count == 2
    assert [ref.event_id for ref in result.evidence_refs] == ["1"]
