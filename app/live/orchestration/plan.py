"""Build scoped tasks from rules and validated model proposals."""

import re
from graphlib import TopologicalSorter

from pydantic import BaseModel, ConfigDict, Field

from app.live.contracts import Capability, InputRef, LiveContext, LiveRequest, TaskPlan, TaskSpec


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dependencies: dict[str, tuple[InputRef, ...]] | None = None
    additional_capabilities: tuple[Capability, ...] = Field(default=(), max_length=3)


def template(
    ctx: LiveContext, req: LiveRequest, *, additional: tuple[Capability, ...] = ()
) -> TaskPlan:
    text = req.message
    tasks: list[TaskSpec] = []
    analysis = any(x in text for x in ("分析", "统计", "热词", "情绪", "讨论什么"))
    draft = bool(re.search("写|改得|生成|拟一", text))
    qa = not (analysis or draft) or any(
        x in text for x in ("总结", "主播何时", "为什么", "另外查", "是否")
    )

    use_analysis = analysis or "analysis" in additional
    use_qa = qa or "qa" in additional

    def add(
        key: str, cap: Capability, *, session: str | None = None, refs: tuple[InputRef, ...] = ()
    ) -> None:
        targets = tuple(
            t
            for t in ctx.targets
            if (not session or session == t.live_session_id)
            and (cap != "analysis" or t.source_type == "danmaku")
        )
        tasks.append(
            TaskSpec(
                task_id=key,
                capability=cap,
                goal=text,
                targets=targets,
                inputs=refs,
                depends_on=tuple(dict.fromkeys(r.task_id for r in refs)),
                style=req.style if cap == "draft" else None,
                count=(2 if "两条" in text or "2条" in text else 1) if cap == "draft" else None,
            )
        )

    if ctx.draft_source or ctx.qa_subject:
        if ctx.draft_source:
            add("d", "draft")
        else:
            add("q", "qa")
        return TaskPlan(tasks=tuple(tasks))

    if use_analysis:
        add("a", "analysis")
    if use_qa:
        sessions = list(dict.fromkeys(t.live_session_id for t in ctx.targets))
        for i, sid in enumerate(sessions):
            add("q" if len(sessions) == 1 else f"q{i+1}", "qa", session=sid)
    if draft or "draft" in additional:
        refs: tuple[InputRef, ...] = ()
        linked_draft = "另外" not in text
        if use_analysis and linked_draft:
            # Literal topics are available even when sentiment is disabled.
            refs = (
                InputRef(task_id="a", field="window"),
                InputRef(task_id="a", field="topics"),
            )
            if "情绪" in text or "情感" in text:
                refs += (InputRef(task_id="a", field="sentiment"),)
        # Adding analysis to a QA-backed draft must preserve its existing QA input.
        if use_qa and linked_draft and (not use_analysis or (qa and not analysis)):
            refs += tuple(
                InputRef(task_id=t.task_id, field="claims") for t in tasks if t.capability == "qa"
            )
        add("d", "draft", refs=refs)
    return TaskPlan(tasks=tuple(tasks))


def validate(plan: TaskPlan, ctx: LiveContext, limit: int) -> None:
    tasks = {t.task_id: t for t in plan.tasks}
    if len(tasks) != len(plan.tasks) or len(tasks) > limit:
        raise ValueError("invalid task count")
    fields = {"qa": {"claims"}, "analysis": {"window", "topics", "sentiment"}, "draft": set()}
    for task in tasks.values():
        if not set(task.targets) <= set(ctx.targets) or not task.targets:
            raise ValueError("invalid targets")
        if len(set(task.depends_on)) != len(task.depends_on) or set(task.depends_on) != {
            ref.task_id for ref in task.inputs
        }:
            raise ValueError("missing dependency")
        for ref in task.inputs:
            if ref.task_id not in tasks or ref.field not in fields[tasks[ref.task_id].capability]:
                raise ValueError("invalid reference")
    tuple(TopologicalSorter({k: t.depends_on for k, t in tasks.items()}).static_order())


def bind(plan: TaskPlan, dependencies: dict[str, tuple[InputRef, ...]]) -> TaskPlan:
    if set(dependencies) != {t.task_id for t in plan.tasks}:
        raise ValueError("unknown tasks")
    tasks = []
    for t in plan.tasks:
        refs = dependencies[t.task_id]
        if (
            not set(t.inputs) <= set(refs)
            or len(refs) != len(set(refs))
            or any(r.allow_partial for r in refs)
        ):
            raise ValueError("cannot weaken required input")
        if t.capability != "draft" and refs:
            raise ValueError("independent tasks")
        tasks.append(
            t.model_copy(
                update=dict(inputs=refs, depends_on=tuple(dict.fromkeys(r.task_id for r in refs)))
            )
        )
    return TaskPlan(tasks=tuple(tasks))
