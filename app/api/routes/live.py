"""Authenticated live chat endpoints. Progress events are independent of graph state."""

from fastapi import APIRouter, Depends, Request
from sse_starlette import JSONServerSentEvent
from sse_starlette.sse import EventSourceResponse

from app.api.dependencies import get_container
from app.core.exceptions import AppError
from app.live.contracts import LiveRequest, LiveResult
from app.live.runtime.service import LiveService
from app.services.container import AppContainer

router = APIRouter(prefix="/live", tags=["live"])


async def _admit(
    request: Request, container: AppContainer = Depends(get_container)
) -> tuple[LiveService, str]:
    runtime = container.live
    if runtime is None:
        raise AppError("live chat unavailable", http_status=503)
    principal_id = await runtime.streamhub.authenticate(
        request.headers.get("authorization", ""), request.state.trace_id
    )
    await runtime.service.admit(principal_id)
    return runtime.service, principal_id


@router.post("/chat", response_model=LiveResult)
async def chat(
    payload: LiveRequest, request: Request, caller: tuple[LiveService, str] = Depends(_admit)
) -> LiveResult:
    service, principal_id = caller
    return await service.run(payload, principal_id, request.state.trace_id)


@router.post("/chat/stream")
async def chat_stream(
    payload: LiveRequest, request: Request, caller: tuple[LiveService, str] = Depends(_admit)
) -> EventSourceResponse:
    service, principal_id = caller

    async def events():
        async for item in service.stream(payload, principal_id, request.state.trace_id):
            yield JSONServerSentEvent(item)

    return EventSourceResponse(events())
