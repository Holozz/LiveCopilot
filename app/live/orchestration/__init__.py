"""Request-local graph with a single writer for typed task results."""

import asyncio
import json
from collections.abc import Mapping
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.core.exceptions import GuardrailError
from app.guardrails.injection import detect_prompt_injection
from app.live.context import contains_target
from app.live.contracts import (
    Analysis,
    Answer,
    Capability,
    Draft,
    Handler,
    LiveContext,
    LiveRequest,
    LiveResult,
    Progress,
    TaskInput,
    TaskPlan,
    TaskResult,
    TaskSpec,
)
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.json_parser import parse_model

from .budget import BudgetLimits, SharedBudget
from .plan import Proposal, bind, template, validate


class State(TypedDict, total=False):
    context: LiveContext
    request: LiveRequest
    budget: SharedBudget
    handlers: Mapping[Capability, Handler]
    progress: Progress | None
    plan: TaskPlan
    required_plan: TaskPlan
    allow_repair: bool
    result: LiveResult


def finish(state: State, **values: Any) -> dict[str, LiveResult]:
    ctx = state["context"]
    return {
        "result": LiveResult(
            trace_id=ctx.trace_id,
            conversation_id=ctx.conversation_id,
            usage=state["budget"].usage(),
            **values,
        )
    }


async def route(state: State) -> dict[str, Any]:
    req = state["request"]
    ctx = state["context"]
    progress = state["progress"]
    if progress:
        await progress("route", "started")
    try:
        detect_prompt_injection(req.message)
        if req.style:
            detect_prompt_injection(req.style)
    except GuardrailError:
        return finish(
            state, kind="REFUSE", status="refused", answer="请求无法处理。", error_code="guardrail"
        )
    if req.message.strip("，,！!？? ") in (
        "你好",
        "你有什么功能",
        "你能做什么",
        "你好，你有什么功能",
        "你好，你能做什么",
    ):
        names = {"qa": "直播问答", "analysis": "弹幕分析", "draft": "弹幕草稿"}
        return finish(
            state,
            kind="DIRECT",
            status="ok",
            answer="当前可用功能为" + "、".join(names[c] for c in state["handlers"]) + "。"
            if state["handlers"]
            else "直播功能暂未启用。",
        )
    if not ctx.targets:
        return finish(
            state,
            kind="CLARIFY",
            status="clarify",
            missing_fields=("live_session_ids",),
            answer="请指定直播场次。",
        )
    return {"plan": template(ctx, req)}


def _observed_topics(task: TaskSpec, prev: TaskResult) -> bool:
    """Only topic-based creative drafts can use an incompletely covered window."""
    return (
        task.capability == "draft"
        and isinstance(prev.typed_output, Analysis)
        and prev.warnings == ("partial_coverage",)
        and prev.error_code is None
        and {r.field for r in task.inputs if r.task_id == prev.task_id} == {"window", "topics"}
        and any(word in task.goal for word in ("话题", "热词", "讨论什么"))
        and not any(
            word in task.goal
            for word in ("情绪", "情感", "气氛", "氛围", "数量", "多少", "总数", "占比", "精确")
        )
    )


def project(task: TaskSpec, done: dict[str, TaskResult]) -> tuple[TaskInput, ...] | None:
    values: dict[str, dict[str, Any]] = {}
    for ref in task.inputs:
        prev = done[ref.task_id]
        if prev.status != "ok" and not (
            prev.status == "partial" and (ref.allow_partial or _observed_topics(task, prev))
        ):
            return None
        value = getattr(prev.typed_output, ref.field, None)
        if not value:
            return None
        values.setdefault(ref.task_id, {})[ref.field] = value
    return tuple(TaskInput(task_id=k, **v) for k, v in values.items())


async def dispatch(
    state: State, task: TaskSpec, inputs: tuple[TaskInput, ...] | None
) -> TaskResult:
    handler = state["handlers"].get(task.capability)

    def failure(**kwargs: Any) -> TaskResult:
        return TaskResult(task_id=task.task_id, capability=task.capability, **kwargs)

    if inputs is None:
        return failure(status="skipped", error_code="dependency_failed")
    if handler is None:
        return failure(status="unavailable", error_code="unavailable")
    budget = state["budget"]
    progress = state["progress"]
    if progress:
        await progress(task.capability, "started")
    try:
        if not budget.remaining_seconds():
            raise TimeoutError
        ctx = state["context"]
        grants = tuple(
            g for g in ctx.scope.ranges if any(contains_target(g, t) for t in task.targets)
        )
        if not all(any(contains_target(g, t) for g in grants) for t in task.targets):
            return failure(status="failed", error_code="forbidden")
        scoped = ctx.model_copy(
            update=dict(
                targets=task.targets, scope=ctx.scope.model_copy(update=dict(ranges=grants))
            )
        )
        async with asyncio.timeout(budget.remaining_seconds()):
            result = await handler(task, scoped, inputs, budget)
        if result.task_id != task.task_id or result.capability != task.capability:
            raise ValueError("task mismatch")
        for ref in result.evidence_refs:
            if not any(
                (ref.room_id, ref.live_session_id, ref.source_type)
                == (t.room_id, t.live_session_id, t.source_type)
                and ref.start_ms < t.to_ms
                and t.from_ms < ref.end_ms
                and any(
                    contains_target(g, t) and g.from_ms <= ref.start_ms and ref.end_ms <= g.to_ms
                    for g in grants
                )
                for t in task.targets
            ):
                return failure(status="failed", error_code="forbidden")
        if (
            isinstance(result.typed_output, Analysis)
            and result.typed_output.window not in task.targets
        ):
            return failure(status="failed", error_code="forbidden")
    except PermissionError:
        result = failure(status="failed", error_code="forbidden")
    except TimeoutError:
        result = failure(status="failed", error_code="timeout")
    except Exception:
        result = failure(status="failed", error_code="failed")
    if progress:
        await progress(task.capability, "completed" if result.typed_output else "failed")
    return result


async def execute(state: State) -> dict[str, LiveResult]:
    tasks = state["plan"].tasks
    replanned = state["plan"].plan_revision != 1
    done: dict[str, TaskResult] = {}
    while len(done) < len(tasks):
        ready = [t for t in tasks if t.task_id not in done and done.keys() >= set(t.depends_on)]
        batch_tasks = ready[: state["budget"].limits.concurrency]
        for i, task in enumerate(batch_tasks):
            if task.capability != "draft" or replanned or not state["allow_repair"]:
                continue
            if project(task, done) is not None:
                continue
            # A planner may add sentiment even when only the window and topics
            # were requested. Never drop a required field or a source dependency.
            required = next(t for t in state["required_plan"].tasks if t.task_id == task.task_id)
            extra = set(task.inputs) - set(required.inputs)
            if (
                extra
                and all(r.field == "sentiment" and r.task_id in required.depends_on for r in extra)
                and project(required, done) is not None
            ):
                batch_tasks[i] = required
                replanned = True
                if state["progress"]:
                    await state["progress"]("replan", "started")
        async with asyncio.TaskGroup() as tg:
            batch = [tg.create_task(dispatch(state, t, project(t, done))) for t in batch_tasks]
        for future in batch:
            item = future.result()
            if item.error_code in ("forbidden", "unauthenticated", "guardrail"):
                return finish(
                    state,
                    kind="REFUSE",
                    status="refused",
                    answer="请求无法处理。",
                    error_code=item.error_code,
                )
            done[item.task_id] = item
    results = tuple(done[t.task_id] for t in tasks)
    lines = []
    for r in results:
        out = r.typed_output
        if isinstance(out, Answer):
            lines.append(out.text)
        elif isinstance(out, Analysis):
            prefix = "覆盖不完整，仅观察到弹幕" if "partial_coverage" in r.warnings else "弹幕共"
            lines.append(f"{prefix} {out.message_count} 条。" + "、".join(out.topics))
        elif isinstance(out, Draft):
            lines.extend(c.text for c in out.candidates)
    status = (
        "ok"
        if all(r.status == "ok" for r in results)
        else "partial"
        if lines
        else "empty"
        if all(r.status == "empty" for r in results)
        else "unavailable"
    )
    return finish(
        state,
        kind="TASK",
        status=status,
        answer="\n".join(lines) or ("未找到内容。" if status == "empty" else "所需能力暂不可用。"),
        results=results,
        citations=tuple(c for r in results for c in r.evidence_refs),
        warnings=tuple(w for r in results for w in r.warnings),
        error_code=next((r.error_code for r in results if r.error_code), None),
    )


def next_node(state: State) -> str:
    return END if "result" in state else "execute"


class LiveGraph:
    def __init__(
        self, llm: LLMProvider, limits: BudgetLimits = BudgetLimits(), *, allow_repair: bool = True
    ):
        self.llm = llm
        self.limits = limits
        self.allow_repair = allow_repair
        graph = StateGraph(State)
        graph.add_node("route", route)
        graph.add_node("planning", self.plan)
        graph.add_node("execute", execute)
        graph.add_edge(START, "route")
        graph.add_conditional_edges("route", next_node, {END: END, "execute": "planning"})
        graph.add_conditional_edges("planning", next_node, {END: END, "execute": "execute"})
        graph.add_edge("execute", END)
        self.graph = graph.compile()

    async def plan(self, state: State) -> dict[str, Any]:
        plan = state["plan"]
        ctx = state["context"]
        try:
            validate(plan, ctx, self.limits.max_tasks)
        except ValueError:
            return finish(
                state,
                kind="TASK",
                status="unavailable",
                error_code="invalid_plan",
                answer="无法在当前范围执行任务。",
            )
        request = state["request"]
        requested = {task.capability for task in plan.tasks}
        extra_allowed = tuple(
            cap
            for cap in state["handlers"]
            if cap not in requested
            and (cap != "analysis" or any(t.source_type == "danmaku" for t in ctx.targets))
        )
        compound = len(plan.tasks) > 1 or (
            bool(extra_allowed)
            and any(
                word in request.message for word in ("然后", "接着", "另外", "顺便", "同时", "再帮")
            )
        )
        if (
            ctx.draft_source
            or ctx.qa_subject
            or isinstance(self.llm, OfflineLLMProvider)
            or not state["handlers"]
            or not compound
        ):
            return {"plan": plan, "required_plan": plan}
        budget = state["budget"]
        spec = {t.task_id: t.capability for t in plan.tasks}
        required = {
            t.task_id: [ref.model_dump(include={"task_id", "field"}) for ref in t.inputs]
            for t in plan.tasks
        }
        prompt = (
            "检查直播助手的任务清单，只返回 JSON。无需直播原文，不回答用户，不修改授权范围。"
            "先判断用户明确要求的动作。统计弹幕、观众讨论内容和热词属于 analysis。"
            "查主播说过什么、发生时间或原因属于 qa。创作、改写弹幕属于 draft。"
            "分析观众话题后据此写弹幕只需要 analysis 和 draft，不需要 qa。"
            f"当前已经安排了{json.dumps(list(spec.values()))}。"
            "默认返回 {}。只有清单缺少用户明确要求的动作时，才返回"
            '{"additional_capabilities":["缺少的能力名"]}，只填差集，不得重复已有能力。'
            "如果动作齐全但用户另指定了草稿输入，可单独返回 dependencies，"
            "不得与 additional_capabilities 同时出现。保留全部必需输入，"
            "只允许追加 analysis 的 window、topics 或 qa 的 claims。"
            f"任务编号对应的能力为{json.dumps(spec)}。"
            f"最小合法方案 {json.dumps({'dependencies': required})}"
        )
        text = request.message
        ticket = await budget.reserve("model", len((prompt + text).encode()) + 512)
        if ticket is None:
            return {"plan": plan, "required_plan": plan}
        tokens = None
        try:
            async with asyncio.timeout(budget.remaining_seconds()):
                response = await self.llm.generate(
                    [{"role": "system", "content": prompt}, {"role": "user", "content": text}],
                    max_tokens=512,
                    response_format={"type": "json_object"},
                )
            tokens = response.usage.total_tokens or None
            proposal = parse_model(response.content, Proposal)
            selected = proposal.additional_capabilities
            if len(selected) != len(set(selected)) or not set(selected) <= set(extra_allowed):
                raise ValueError("invalid capabilities")
            if selected and proposal.dependencies is not None:
                raise ValueError("expanded tasks use server-owned dependencies")
            required_plan = template(ctx, request, additional=selected) if selected else plan
            bound = (
                bind(required_plan, proposal.dependencies)
                if proposal.dependencies is not None
                else required_plan
            )
            validate(bound, ctx, self.limits.max_tasks)
            return {"plan": bound, "required_plan": required_plan}
        except Exception:
            # One deterministic repair. Never rerun a completed branch.
            if not self.allow_repair:
                return finish(
                    state,
                    kind="TASK",
                    status="unavailable",
                    error_code="invalid_plan",
                    answer="无法在当前范围执行任务。",
                )
            if state["progress"]:
                await state["progress"]("replan", "started")
            return {"plan": plan.model_copy(update={"plan_revision": 2}), "required_plan": plan}
        finally:
            await budget.settle(ticket, tokens=tokens)

    async def run(
        self,
        context: LiveContext,
        request: LiveRequest,
        handlers: Mapping[Capability, Handler],
        progress: Progress | None = None,
    ) -> LiveResult:
        state: State = dict(
            context=context,
            request=request,
            budget=SharedBudget(self.limits),
            allow_repair=self.allow_repair,
            handlers=handlers,
            progress=progress,
        )
        result: LiveResult = (await self.graph.ainvoke(state))["result"]
        return result
