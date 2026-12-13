import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from app.live.contracts import InputRef, LiveRequest, TaskPlan
from app.live.orchestration import LiveGraph
from app.live.orchestration.budget import BudgetLimits, SharedBudget
from app.live.orchestration.plan import template, validate
from app.providers.base import LLMResponse
from app.providers.fake import OfflineLLMProvider
from tests.live.shared.fakes import CONTEXT, HANDLERS, TRANSCRIPT, Clock, fake_handler


async def test_draft_from_topics_without_sentiment():
    async def literal_analysis(task, *args):
        result = await fake_handler(task, *args)
        assert result.typed_output is not None
        return result.model_copy(
            update={"typed_output": result.typed_output.model_copy(update={"sentiment": None})}
        )

    result = await LiveGraph(OfflineLLMProvider()).run(
        CONTEXT,
        LiveRequest(message="分析弹幕话题，照着气氛写两条弹幕"),
        {"analysis": literal_analysis, "draft": fake_handler},
    )
    assert result.status == "ok"
    assert [r.status for r in result.results] == ["ok", "ok"]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("你好，你有什么功能", []),
        ("分析最近五分钟大家在讨论什么，照着气氛写两条弹幕", ["analysis", "draft"]),
        ("把这条弹幕改得幽默一点：缓存命中了", ["draft"]),
        ("刚才发生什么了", ["qa"]),
        ("主播第 480 秒为什么说不推荐默认开启 Redis？", ["qa"]),
    ],
)
async def test_route(text, expected):
    result = await LiveGraph(OfflineLLMProvider()).run(CONTEXT, LiveRequest(message=text), HANDLERS)
    assert result.status == "ok" and [r.capability for r in result.results] == expected
    assert result.usage.model_calls == 0
    if len(expected) == 2:
        assert len(result.results[-1].typed_output.candidates) == 2


@pytest.mark.parametrize("emotion", [False, True])
async def test_prompt_minimum_plan_runs_without_repair(emotion):
    llm = AsyncMock()
    progress = AsyncMock()

    async def answer(messages, **kwargs):
        return LLMResponse(messages[0]["content"].split("最小合法方案 ")[1])

    llm.generate.side_effect = answer
    result = await LiveGraph(llm).run(
        CONTEXT,
        LiveRequest(message="分析弹幕" + ("情绪" if emotion else "") + "写两条弹幕"),
        HANDLERS,
        progress,
    )
    prompt = llm.generate.await_args.args[0][0]["content"]
    refs = json.loads(prompt.split("最小合法方案 ")[1])["dependencies"]["d"]
    assert [ref["field"] for ref in refs] == ["window", "topics"] + (
        ["sentiment"] if emotion else []
    )
    assert result.status == "ok"
    assert all(call.args[0] != "replan" for call in progress.await_args_list)


@pytest.mark.parametrize("required", [False, True])
async def test_replan_only_optional_sentiment_after_analysis(required):
    llm = AsyncMock()
    llm.generate.return_value = LLMResponse(
        json.dumps(
            {
                "dependencies": {
                    "a": [],
                    "d": [{"task_id": "a", "field": f} for f in ("window", "topics", "sentiment")],
                }
            }
        )
    )
    progress = AsyncMock()
    calls = []

    async def handle(task, *args):
        calls.append(task.task_id)
        result = await fake_handler(task, *args)
        if task.capability == "analysis":
            output = result.typed_output.model_copy(update={"sentiment": None})
            return result.model_copy(update={"typed_output": output})
        assert [ref.field for ref in task.inputs] == ["window", "topics"]
        return result

    result = await LiveGraph(llm).run(
        CONTEXT,
        LiveRequest(message="分析弹幕" + ("情绪" if required else "") + "写两条弹幕"),
        {"analysis": handle, "draft": handle},
        progress,
    )
    assert calls == (["a"] if required else ["a", "d"])
    assert result.results[-1].status == ("skipped" if required else "ok")
    assert sum(c.args[0] == "replan" for c in progress.await_args_list) == int(not required)
    assert llm.generate.await_count == 1


@pytest.mark.parametrize(
    "proposal,expected",
    [
        ({"additional_capabilities": ["analysis"]}, ["analysis", "qa"]),
        ({"additional_capabilities": ["qa"]}, ["qa"]),
        ({"additional_capabilities": ["analysis", "analysis"]}, ["qa"]),
        ({"additional_capabilities": ["analysis"], "room_id": "99"}, ["qa"]),
        ({"additional_capabilities": ["publish"]}, ["qa"]),
    ],
)
async def test_compound_planner_can_add_an_authorized_missing_capability(proposal, expected):
    llm = AsyncMock()
    llm.generate.return_value = LLMResponse(json.dumps(proposal))
    result = await LiveGraph(llm).run(
        CONTEXT,
        LiveRequest(message="主播何时提到 Redis？顺便给一下观众刷屏最多的词。"),
        HANDLERS,
    )
    assert [r.capability for r in result.results] == expected
    assert result.usage.model_calls == 1


@pytest.mark.parametrize(
    "enabled,has_danmaku,max_tasks", [(False, True, 3), (True, False, 3), (True, True, 1)]
)
async def test_compound_planner_respects_available_capabilities_and_task_limit(
    enabled, has_danmaku, max_tasks
):
    llm = AsyncMock()
    llm.generate.return_value = LLMResponse('{"additional_capabilities":["analysis"]}')
    context = CONTEXT if has_danmaku else CONTEXT.model_copy(update={"targets": (TRANSCRIPT,)})
    handlers = HANDLERS if enabled else {"qa": fake_handler}
    result = await LiveGraph(llm, BudgetLimits(max_tasks=max_tasks)).run(
        context,
        LiveRequest(message="主播何时提到 Redis？顺便给一下观众刷屏最多的词。"),
        handlers,
    )
    assert [r.capability for r in result.results] == ["qa"]


async def test_planner_added_analysis_keeps_required_qa_dependency():
    llm = AsyncMock()
    llm.generate.return_value = LLMResponse('{"additional_capabilities":["analysis"]}')
    observed = []

    async def draft(task, context, inputs, budget):
        observed.extend(inputs)
        return await fake_handler(task, context, inputs, budget)

    result = await LiveGraph(llm).run(
        CONTEXT,
        LiveRequest(message="总结主播为什么推荐 Redis，再写一条弹幕，也给一下观众刷屏最多的词。"),
        {**HANDLERS, "draft": draft},
    )
    assert result.status == "ok"
    assert {i.task_id for i in observed} == {"a", "q"}
    assert all(i.window is not None and i.topics for i in observed if i.task_id == "a")
    assert all(i.claims for i in observed if i.task_id == "q")


async def test_exhausted_planner_budget_uses_template():
    llm = AsyncMock()
    result = await LiveGraph(llm, BudgetLimits(models=0)).run(
        CONTEXT, LiveRequest(message="统计热词并写两条弹幕"), HANDLERS
    )
    llm.generate.assert_not_called()
    assert [r.capability for r in result.results] == ["analysis", "draft"]


async def test_parallel_and_repair():
    llm = AsyncMock()
    llm.generate.return_value = LLMResponse("bad")
    barrier = asyncio.Barrier(2)
    finished = []

    async def handle(task, *args):
        await asyncio.wait_for(barrier.wait(), 1)
        if task.capability == "analysis":
            await asyncio.sleep(0.02)
        finished.append(task.task_id)
        return await fake_handler(task, *args)

    result = await LiveGraph(llm).run(
        CONTEXT,
        LiveRequest(message="统计最近五分钟弹幕数量，另外查主播何时提到 Redis"),
        {"analysis": handle, "qa": handle},
    )
    assert finished == ["q", "a"] and [r.task_id for r in result.results] == ["a", "q"]
    assert result.usage.model_calls == 1 and result.status == "ok"


async def test_partial_and_skip():
    graph = LiveGraph(OfflineLLMProvider())
    draft = AsyncMock()
    result = await graph.run(CONTEXT, LiveRequest(message="分析话题写两条弹幕"), {"draft": draft})
    draft.assert_not_called()
    assert [r.status for r in result.results] == ["unavailable", "skipped"]
    result = await graph.run(
        CONTEXT, LiveRequest(message="统计弹幕，另外查主播何时提到 Redis"), {"qa": fake_handler}
    )
    assert result.status == "partial" and result.citations


async def test_timeout():
    async def slow(*args):
        await asyncio.sleep(2)

    result = await LiveGraph(OfflineLLMProvider(), BudgetLimits(timeout_seconds=0.2)).run(
        CONTEXT, LiveRequest(message="总结"), {"qa": slow}
    )
    assert result.error_code == "timeout"


async def test_shared_limit():
    clock = Clock()
    b = SharedBudget(BudgetLimits(tools=1, tokens=513), clock.monotonic)
    assert await asyncio.gather(b.reserve("tool"), b.reserve("tool")) == [1, None]
    assert await b.reserve("model", 2) is None
    assert await b.reserve("model", 1) == 2
    assert await b.reserve("model", 512, final=True) == 3
    clock.advance(31)
    assert await b.reserve("model", final=True) is None


def test_invalid_dag():
    a, q = template(CONTEXT, LiveRequest(message="统计弹幕，另外查主播何时提到 Redis")).tasks

    def edge(task, parent, field):
        return task.model_copy(
            update=dict(depends_on=(parent,), inputs=(InputRef(task_id=parent, field=field),))
        )

    for tasks in [
        (a, a),
        (edge(a, "q", "claims"), edge(q, "a", "topics")),
        (edge(a, "x", "claims"), q),
        (edge(a, "q", "topics"), q),
        (a.model_copy(update=dict(depends_on=("q",))), q),
    ]:
        with pytest.raises(ValueError):
            validate(TaskPlan(tasks=tasks), CONTEXT, 3)
