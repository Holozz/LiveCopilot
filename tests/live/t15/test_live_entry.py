"""Exercise the normal FastAPI entry with the migrated SQLite projection."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr
from sse_starlette.sse import AppStatus

from alembic import command
from alembic.config import Config
from app.config.settings import Settings
from app.live.contracts import AccessScope, LiveEvent, Target
from app.main import create_app
from app.providers.base import LLMResponse

CHAT = "/api/v1/live/chat"
DATA = json.loads(
    (Path(__file__).parents[3] / "eval/live_baseline/replay.json").read_text(encoding="utf-8")
)


class DraftModel:
    async def generate(self, messages, **kwargs):
        return LLMResponse('{"candidates":["缓存命中啦，数据库总算能喘口气了。"]}')


def migrate(url):
    config = Config("alembic.ini")
    config.attributes["migration_url"] = url
    command.upgrade(config, "head")


@pytest.fixture
def database_url(tmp_path):
    path = (tmp_path / "test.db").as_posix()
    migrate("sqlite:///" + path)
    return "sqlite+aiosqlite:///" + path


async def do_replay(monkeypatch, database_url, case):
    monkeypatch.setattr(AppStatus, "should_exit_event", None)
    now = datetime.now(UTC)
    anchor = now.replace(microsecond=now.microsecond // 1000 * 1000)
    monkeypatch.setattr("app.live.runtime.service.utcnow", lambda: anchor)
    if case == "draft":
        monkeypatch.setattr(
            "app.services.container.DeepSeekProvider", lambda settings: DraftModel()
        )
    app = create_app(
        Settings(
            live_enabled=True,
            live_qa_enabled=True,
            live_analysis_enabled=True,
            live_drafts_enabled=case == "draft",
            database_url=database_url,
            deepseek_api_key=SecretStr("mock") if case == "draft" else SecretStr(""),
            streamhub_auth_url="http://auth",
            streamhub_live_url="http://live",
            streamhub_copilot_token=SecretStr("mock-scope"),
        )
    )
    start = anchor - timedelta(minutes=10)
    test_scope = AccessScope(
        principal_id="17",
        authz_version="v1",
        expires_at_utc=anchor + timedelta(minutes=2),
        ranges=tuple(
            Target(
                room_id="42",
                live_session_id="501",
                source_type=s,
                from_ms=0,
                to_ms=600000,
                started_at_utc=start,
            )
            for s in ("transcript", "danmaku")
        ),
    )
    mode = ""
    async with app.router.lifespan_context(app):
        runtime = app.state.container.live
        store = runtime.store
        for name in ("overlap", "t1", "fixed", "d1", "d2", "d1", "withdraw", "d2"):
            raw = DATA["events"][name]
            await store.append(
                LiveEvent(
                    **{
                        **raw,
                        "room_id": "42",
                        "received_at_utc": anchor - timedelta(milliseconds=1),
                    }
                )
            )

        async def upstream(request):
            if request.url.host == "auth":
                assert request.headers["authorization"] == "Bearer caller"
                return httpx.Response(200, json={"success": True, "data": {"userId": 17}})
            assert request.url.path == "/internal/copilot/v1/scope"
            assert request.headers["authorization"] == "Bearer mock-scope"
            params = json.loads(request.content)
            assert params["principal_id"] == "17"
            result = test_scope
            if params["room_id"] and mode == "revoke":
                result = test_scope.model_copy(update={"ranges": ()})
            elif params["room_id"] and mode == "withdraw":
                await store.append(
                    LiveEvent(
                        **{
                            **DATA["events"]["fixed"],
                            "room_id": "42",
                            "revision": 3,
                            "received_at_utc": anchor,
                            "op": "delete",
                            "text": None,
                        }
                    )
                )
            return httpx.Response(
                200, json={"success": True, "data": result.model_dump(mode="json")}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as upstream_client:
            runtime.streamhub._client = upstream_client
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://application",
                headers={"Authorization": "Bearer caller"},
            ) as client:
                if case == "analysis":
                    reply = await client.post(
                        CHAT,
                        json={"message": "统计最近五分钟弹幕数量", "source_types": ["danmaku"]},
                    )
                    item = reply.json()
                    assert item["status"] == "partial"
                    assert item["results"][0]["typed_output"]["message_count"] == 1
                    assert [r["event_id"] for r in item["citations"]] == ["9001"]
                    return
                if case == "draft":
                    reply = await client.post(
                        CHAT,
                        json={
                            "message": "把这条弹幕改得幽默一点：缓存命中了",
                            "source_types": ["danmaku"],
                        },
                    )
                    item = reply.json()
                    assert item["status"] == "ok"
                    assert len(item["results"][0]["typed_output"]["candidates"]) == 1
                    assert item["usage"]["model_calls"] == 1
                    return
                params = {"message": "总结最近五分钟", "source_types": ["transcript"]}
                reply = await client.post(CHAT, json=params)
                item = reply.json()
                assert item["status"] in {"ok", "partial"}
                assert "不推荐默认开启 Redis" in item["answer"]
                assert [(c["event_id"], c["revision"]) for c in item["citations"]] == [
                    ("2", 1),
                    ("4", 2),
                ]
                assert item["usage"]["model_calls"] == 0
                assert all(c["start_ms"] < c["end_ms"] for c in item["citations"])
                for mode in ("", "revoke", "withdraw"):
                    reply = await client.post(CHAT + "/stream", json=params)
                    reply.raise_for_status()
                    frames = [
                        json.loads(line[5:])
                        for line in reply.text.splitlines()
                        if line.startswith("data:")
                    ]
                    assert frames[0]["event"] == "started" and frames[-1]["event"] == "done"
                    answer = frames[-2]["data"]
                    tokens = "".join(f["text"] for f in frames if f["event"] == "token")
                    if mode:
                        assert not tokens and not answer["citations"]
                        assert "不推荐默认开启 Redis" not in reply.text
                        if mode == "revoke":
                            assert answer["status"] == "refused"
                    else:
                        assert tokens == answer["answer"] == item["answer"]
                        assert answer["citations"] == item["citations"]


@pytest.mark.parametrize("case", ["qa", "analysis", "draft"])
async def test_migrated_entry_replay(monkeypatch, database_url, case):
    await do_replay(monkeypatch, database_url, case)
