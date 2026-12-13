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
from app.live.contracts import (
    Analysis,
    Capability,
    ContextProvider,
    EventRef,
    EventStore,
    Graph,
    Handler,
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
    ) -> None:
        self.context = context
        self.graph = graph
        self.handlers = handlers
        self.limiter = limiter
        self.store = store

    async def _is_current(self, result: LiveResult, context: LiveContext) -> bool:
        if self.store is None or result.status not in ("ok", "partial"):
            return True
        refs = dict.fromkeys(
            (*result.citations, *(ref for task in result.results for ref in task.evidence_refs))
        )
        if refs:

            def key(ref: EventRef) -> EventRef:
                return EventRef.model_validate(ref.model_dump(include=set(EventRef.model_fields)))

            rows = await self.store.verify(context.scope, tuple(dict.fromkeys(map(key, refs))))
            visible = {(key(row), row.start_ms, row.end_ms) for row in rows if row.op == "upsert"}
            if not all((key(ref), ref.start_ms, ref.end_ms) in visible for ref in refs):
                return False
        for task in result.results:
            output = task.typed_output
            if (
                isinstance(output, Analysis)
                and (await self.store.version(output.window)).change_seq != output.processed_through
            ):
                return False
        return utcnow() < context.scope.expires_at_utc if context.targets else True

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
                elif not await self._is_current(result, resolved):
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
