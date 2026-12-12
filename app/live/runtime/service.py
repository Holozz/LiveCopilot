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
    Capability,
    ContextProvider,
    Graph,
    Handler,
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
    ) -> None:
        self.context = context
        self.graph = graph
        self.handlers = handlers
        self.limiter = limiter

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
