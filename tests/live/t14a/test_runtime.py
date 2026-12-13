import asyncio
import json
from unittest.mock import AsyncMock

import httpx
from fastapi.testclient import TestClient
from sse_starlette.sse import AppStatus

from app.config.settings import Settings
from app.live.contracts import LiveRequest
from app.live.orchestration import LiveGraph
from app.live.runtime.service import LiveService
from app.main import create_app
from app.providers.fake import OfflineLLMProvider
from tests.live.shared.fakes import AS_OF, CONTEXT, HANDLERS, SCOPE

PATH = "/api/v1/live/chat"


def test_disabled():
    assert PATH not in create_app(Settings(live_enabled=False)).openapi()["paths"]


def test_authenticated_stream(monkeypatch):
    monkeypatch.setattr(AppStatus, "should_exit_event", None)
    monkeypatch.setattr("app.live.runtime.service.utcnow", lambda: AS_OF)
    app = create_app(
        Settings(
            live_enabled=True,
            streamhub_auth_url="http://auth",
            streamhub_live_url="http://live",
            streamhub_copilot_token="service",
        )
    )
    revoked = False

    def reply(request):
        if request.url.host == "auth":
            assert request.headers["authorization"] == "Bearer caller"
            return httpx.Response(200, json={"success": True, "data": {"userId": 17}})
        assert request.url.path == "/internal/copilot/v1/scope"
        assert request.headers["authorization"] == "Bearer service"
        assert json.loads(request.content)["principal_id"] == "17"
        data = SCOPE.model_dump(mode="json")
        if revoked and json.loads(request.content)["room_id"]:
            data["ranges"] = []
        return httpx.Response(200, json={"success": True, "data": data})

    with TestClient(app) as client:
        runtime = app.state.container.live
        runtime.streamhub._client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
        runtime.service.context.clock = lambda: AS_OF
        body = {"message": "总结最近五分钟"}
        assert client.post(PATH, json=body, headers={"X-User-Id": "17"}).status_code == 401
        client.headers["authorization"] = "Bearer caller"
        assert client.post(PATH, json=body).json()["status"] == "unavailable"
        runtime.service.handlers = HANDLERS
        result = client.post(PATH, json=body).json()
        assert result["status"] == "ok"
        for revoked in (False, True):
            response = client.post(PATH + "/stream", json=body)
            frames = [
                json.loads(line[5:]) for line in response.iter_lines() if line.startswith("data:")
            ]
            assert frames[0]["event"] == "started" and frames[-1]["event"] == "done"
            answer = frames[-2]["data"]
            tokens = "".join(f["text"] for f in frames if f["event"] == "token")
            if revoked:
                assert (
                    not tokens
                    and answer["status"] == "refused"
                    and not answer["results"]
                    and "Redis" not in response.text
                )
            else:
                assert tokens == answer["answer"] == result["answer"]


async def test_disconnect():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow(*args):
        started.set()
        try:
            await asyncio.sleep(20)
        finally:
            cancelled.set()

    provider = AsyncMock()
    provider.resolve.return_value = CONTEXT.model_copy(update={"conversation_id": "chat"})
    memory = AsyncMock()
    service = LiveService(
        provider, LiveGraph(OfflineLLMProvider()), {"qa": slow}, AsyncMock(), memory=memory
    )
    stream = service.stream(LiveRequest(message="总结", conversation_id="chat"), "17", "t")
    await anext(stream)
    await anext(stream)
    await asyncio.wait_for(started.wait(), 2)
    await stream.aclose()
    assert cancelled.is_set()
    provider.recheck.assert_not_called()
    memory.append.assert_not_awaited()
