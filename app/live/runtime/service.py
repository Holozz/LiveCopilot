"""One execution path for both live chat transports. Never publish an unverified answer."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Mapping
from typing import Any

from anyio import CancelScope

from app.core.exceptions import RateLimitError
from app.core.time import utcnow
from app.infra.rate_limit import RateLimiter
from app.live.context.followup import EVIDENCE_WINDOW_MS, follow_up
from app.live.context.memory import (
    ConversationStore,
    ConversationTurn,
    build_turn,
    conversation_key,
    eligible_turns,
    select_material,
)
from app.live.contracts import (
    Analysis,
    Capability,
    ContextProvider,
    EventRef,
    EventStore,
    Graph,
    Handler,
    LiveCitation,
    LiveContext,
    LiveRequest,
    LiveResult,
    Progress,
    Stage,
    StageStatus,
)

logger = logging.getLogger(__name__)


class LiveService:
    def __init__(
        self,
        context: ContextProvider,
        graph: Graph,
        handlers: Mapping[Capability, Handler],
        limiter: RateLimiter,
        *,
        store: EventStore | None = None,
        memory: ConversationStore | None = None,
    ) -> None:
        self.context = context
        self.graph = graph
        self.handlers = handlers
        self.limiter = limiter
        self.store = store
        self.memory = memory

    async def _is_current(self, result: LiveResult, context: LiveContext) -> bool:
        if self.store is None or result.status not in ("ok", "partial"):
            return True
        refs = dict.fromkeys(
            (*result.citations, *(ref for task in result.results for ref in task.evidence_refs))
        )
        analyses = tuple(
            task.typed_output for task in result.results if isinstance(task.typed_output, Analysis)
        )
        return await self._artifacts_current(tuple(refs), analyses, context)

    async def _artifacts_current(
        self, refs: tuple[LiveCitation, ...], analyses: tuple[Analysis, ...], context: LiveContext
    ) -> bool:
        if self.store is None:
            return not (refs or analyses)
        if refs:

            def key(ref: EventRef) -> EventRef:
                return EventRef.model_validate(ref.model_dump(include=set(EventRef.model_fields)))

            rows = await self.store.verify(context.scope, tuple(dict.fromkeys(map(key, refs))))
            visible = {(key(row), row.start_ms, row.end_ms) for row in rows if row.op == "upsert"}
            if not all((key(ref), ref.start_ms, ref.end_ms) in visible for ref in refs):
                return False
        for output in analyses:
            if (await self.store.version(output.window)).change_seq != output.processed_through:
                return False
        return utcnow() < context.scope.expires_at_utc if context.targets else True

    async def _history_current(self, turn: ConversationTurn, context: LiveContext) -> bool:
        return await self._artifacts_current(
            turn.citations, (turn.analysis,) if turn.analysis else (), context
        )

    async def _resolve_follow_up(
        self, context: LiveContext, request: LiveRequest
    ) -> tuple[LiveContext | LiveResult, ConversationTurn | None]:
        reference = follow_up(request.message)
        if reference is None:
            return context, None
        key = conversation_key(context)
        if self.memory is not None and key is not None:
            history = await self.memory.recent(key)
            turn = next(
                (
                    item
                    for item in reversed(history)
                    if not reference.earlier_draft or item.candidates
                ),
                None,
            )
            if turn is not None and turn in eligible_turns(context, history):
                material = select_material(turn, reference)
                if material and (material.citations or material.topic_window):
                    # A topic labels the prior answer. The new answer must use fresh evidence.
                    turn = turn.model_copy(
                        update={"citations": material.citations or turn.citations, "analysis": None}
                    )
                if material and await self._history_current(turn, context):
                    if reference.kind == "draft":
                        return context.model_copy(update={"draft_source": material.text}), turn
                    targets = context.targets
                    anchor = None
                    if not context.explicit_time:
                        windows = (
                            (material.topic_window,) if material.topic_window else turn.targets
                        )
                        lower = min(t.from_ms for t in windows)
                        upper = max(t.to_ms for t in windows)
                        if anchor := material.anchor:
                            lower = max(lower, anchor.start_ms - EVIDENCE_WINDOW_MS)
                            upper = min(upper, anchor.end_ms + EVIDENCE_WINDOW_MS)
                        targets = tuple(
                            t.model_copy(
                                update={
                                    "from_ms": max(lower, t.from_ms),
                                    "to_ms": min(upper, t.to_ms),
                                }
                            )
                            for t in targets
                            if max(lower, t.from_ms) < min(upper, t.to_ms)
                        )
                    if targets:
                        return context.model_copy(
                            update={
                                "qa_subject": material.text,
                                "targets": targets,
                                "qa_anchor": anchor,
                                "qa_source": "transcript" if reference.kind == "speaker" else None,
                            }
                        ), turn
        return LiveResult(
            trace_id=context.trace_id,
            conversation_id=context.conversation_id,
            kind="CLARIFY",
            status="clarify",
            missing_fields=("material",),
            answer="请指出要继续讨论的内容，或提供要修改的弹幕原文。",
        ), None

    async def admit(self, principal_id: str) -> None:
        if not await self.limiter.allow(f"live:{principal_id}"):
            raise RateLimitError()

    async def run(
        self,
        payload: LiveRequest,
        principal_id: str,
        trace_id: str,
        progress: Progress | None = None,
    ) -> LiveResult:
        started = time.monotonic()
        now = utcnow()
        as_of = now.replace(microsecond=(now.microsecond // 1000) * 1000)
        try:
            resolved = await self.context.resolve(principal_id, payload, as_of, trace_id=trace_id)
            previous = None
            if isinstance(resolved, LiveContext) and payload.conversation_id is not None:
                resolved, previous = await self._resolve_follow_up(resolved, payload)
            if isinstance(resolved, LiveResult):
                result = resolved
            else:
                result = await self.graph.run(resolved, payload, self.handlers, progress)
                if resolved.targets and not await self.context.recheck(
                    resolved.scope, resolved.targets
                ):
                    result = LiveResult(
                        trace_id=trace_id,
                        conversation_id=payload.conversation_id,
                        kind="REFUSE",
                        status="refused",
                        error_code="forbidden",
                        answer="无权访问请求的内容。",
                        usage=result.usage,
                    )
                elif not await self._is_current(result, resolved) or (
                    previous is not None and not await self._history_current(previous, resolved)
                ):
                    result = LiveResult(
                        trace_id=trace_id,
                        conversation_id=payload.conversation_id,
                        kind="TASK",
                        status="unavailable",
                        answer="直播证据已变化，请重试。",
                        warnings=("stale_evidence",),
                        error_code="insufficient_evidence",
                        usage=result.usage,
                    )
                elif self.memory is not None:
                    turn = build_turn(
                        resolved,
                        payload,
                        result,
                        previous=previous,
                    )
                    if turn is not None:
                        await self.memory.append(turn)
        except Exception as exc:
            # Do not serialize exceptions containing credentials, prompts or private data.
            logger.error("live_execution_failed trace=%s type=%s", trace_id, type(exc).__name__)
            result = LiveResult(
                trace_id=trace_id,
                conversation_id=payload.conversation_id,
                kind="TASK",
                status="failed",
                error_code="failed",
                answer="直播助手暂时不可用，请稍后重试。",
            )
        elapsed = int((time.monotonic() - started) * 1000)
        logger.info(
            "live_completed trace=%s status=%s elapsed_ms=%d", trace_id, result.status, elapsed
        )
        return result.model_copy(update={"elapsed_ms": elapsed})

    async def stream(
        self, payload: LiveRequest, principal_id: str, trace_id: str
    ) -> AsyncIterator[dict[str, Any]]:
        yield {"event": "started", "trace_id": trace_id}
        events: asyncio.Queue[tuple[Stage, StageStatus] | None] = asyncio.Queue()

        async def progress(node: Stage, status: StageStatus) -> None:
            events.put_nowait((node, status))

        task = asyncio.create_task(self.run(payload, principal_id, trace_id, progress))
        task.add_done_callback(lambda _: events.put_nowait(None))
        try:
            while (event := await events.get()) is not None:
                yield {"event": "node", "node": event[0], "status": event[1]}
            result = await task
        finally:
            if not task.done():
                task.cancel()
                with CancelScope(shield=True):
                    await asyncio.gather(task, return_exceptions=True)

        if result.status in ("ok", "partial"):
            for offset in range(0, len(result.answer), 48):
                yield {"event": "token", "text": result.answer[offset : offset + 48]}
        yield {"event": "answer", "data": result.model_dump(mode="json")}
        yield {"event": "done", "trace_id": trace_id}
