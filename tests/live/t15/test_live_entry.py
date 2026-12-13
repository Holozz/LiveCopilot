"""Exercise the normal FastAPI entry with the migrated SQLite projection."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pydantic import SecretStr
from redis.exceptions import ConnectionError as RedisConnectionError
from sse_starlette.sse import AppStatus

from alembic import command
from alembic.config import Config
from app.config.settings import Settings
from app.live.analysis import WindowConsumer
from app.live.contracts import AccessScope, LiveEvent, Target
from app.main import create_app
from app.providers.base import LLMResponse

CHAT = "/api/v1/live/chat"
DATA = json.loads(
    (Path(__file__).parents[3] / "eval/live_baseline/replay.json").read_text(encoding="utf-8")
)


class DraftModel:
    async def generate(self, messages, **kwargs):
        if "dependencies" in messages[0]["content"]:
            return LLMResponse(
                '{"dependencies":{"a":[],"d":[{"task_id":"a","field":"window"},'
                '{"task_id":"a","field":"topics"}]}}'
            )
        if "Redis" in messages[-1]["content"]:
            return LLMResponse('{"candidates":["Redis 飞起来了，缓存今天状态真好。"]}')
        return LLMResponse('{"candidates":["缓存命中啦，数据库总算能喘口气了。"]}')


class MemoryDraftModel(DraftModel):
    async def generate(self, messages, **kwargs):
        payload = json.loads(messages[-1]["content"])
        if payload.get("question") == "刚才提到的第二个看点是什么？":
            ref, row = next(reversed(payload["evidence"].items()))
            assert row["text"] == "附近的另一句转写。"
            return LLMResponse(
                json.dumps({"claims": [{"text": row["text"], "evidence_ids": [ref]}]})
            )
        if "source" not in payload:
            return LLMResponse('{"supported":true}' if "claims" in payload else "{}")
        if payload["source"]:
            assert payload["source"] == "Redis 缓存来上班了。"
            return LLMResponse('{"candidates":["Redis 缓存今天连工牌都跑飞了。"]}')
        return LLMResponse('{"candidates":["Redis 缓存已经就位。","Redis 缓存来上班了。"]}')


def memory_redis():
    rows = {}
    pending = MagicMock()
    pending.__aenter__.return_value = pending

    def append(key, value):
        rows.setdefault(key, []).append(value)

    def trim(key, start, stop):
        assert (start, stop) == (-5, -1)
        rows[key] = rows[key][start:]

    pending.rpush.side_effect = append
    pending.ltrim.side_effect = trim
    pending.execute = AsyncMock()
    client = MagicMock()
    client.lrange = AsyncMock(side_effect=lambda key, start, stop: rows.get(key, [])[start:])
    client.pipeline.return_value = pending
    return client


async def replay_dialogue(client, runtime, store, redis, anchor):
    for name in ("late", "d1"):
        item = DATA["events"][name]
        await store.append(LiveEvent(**{**item, "room_id": "42", "received_at_utc": anchor}))
    await store.append(
        LiveEvent(
            **{
                **DATA["events"]["d1"],
                "room_id": "42",
                "event_id": "9012",
                "start_ms": 486000,
                "end_ms": 486001,
                "received_at_utc": anchor,
                "text": "MySQL 方案可以试试",
            }
        )
    )
    await store.append(
        LiveEvent(
            **{
                **DATA["events"]["d1"],
                "room_id": "42",
                "event_id": "9000",
                "start_ms": 200000,
                "end_ms": 200001,
                "received_at_utc": anchor,
            }
        )
    )
    chat = {"conversation_id": "dialogue-1", "room_id": "42"}

    async def ask(message, **fields):
        response = await client.post(CHAT, json={**chat, "message": message, **fields})
        response.raise_for_status()
        return response.json()

    opening = "主播何时提到 Redis"
    follow_ups = ["他刚才为什么这么说？", "再展开讲讲。", "那观众对此有什么评价？"]
    reads = redis.lrange.await_count
    first = await ask(opening, time_hint="最近三分钟", source_types=["transcript"])
    assert [ref["event_id"] for ref in first["citations"]] == ["4"]
    assert redis.lrange.await_count == reads

    memory = runtime.service.memory
    try:
        runtime.service.memory = None
        for message in follow_ups:
            response = await ask(message)
            assert response["status"] == "clarify" and not response["citations"]
    finally:
        runtime.service.memory = memory

    why = await ask(follow_ups[0], source_types=["transcript"])
    assert [ref["event_id"] for ref in why["citations"]][:1] == ["4"]
    assert {ref["event_id"] for ref in why["citations"]} == {"4", "5"}
    assert "尚不足以确认原因" in why["answer"]
    more = await ask(follow_ups[1], source_types=["transcript"])
    assert [ref["event_id"] for ref in more["citations"]][:1] == ["4"]
    response = await ask(follow_ups[2], source_types=["danmaku"])
    assert [(ref["source_type"], ref["event_id"]) for ref in response["citations"]] == [
        ("danmaku", "9001")
    ]

    explicit = await ask("观众对这个 MySQL 方案怎么看？", source_types=["danmaku"])
    assert [ref["event_id"] for ref in explicit["citations"]] == ["9012"]

    narrowed = {"conversation_id": "narrowed"}
    opening_reply = await ask(opening, **narrowed)
    assert "4" in {ref["event_id"] for ref in opening_reply["citations"]}
    why = await ask(follow_ups[0], source_types=["transcript"], **narrowed)
    assert why["citations"][0]["event_id"] == "4"

    compound = {"conversation_id": "compound", "source_types": ["transcript"]}
    await ask("总结主播发言", time_hint="第 7 分钟到第 9 分钟", **compound)
    both = await ask("刚才提到的第二个看点是什么？根据它写两条弹幕", **compound)
    assert [item["capability"] for item in both["results"]] == ["qa", "draft"]
    assert len(both["results"][1]["typed_output"]["candidates"]) == 2

    await ask(opening, time_hint="最近三分钟", source_types=["transcript"])
    historical = await ask(
        follow_ups[2], time_hint="第 3 分钟到第 4 分钟", source_types=["danmaku"]
    )
    assert [ref["event_id"] for ref in historical["citations"]] == ["9000"]
    bad_range = await ask(follow_ups[2], time_hint="第 4 分钟到第 3 分钟")
    assert bad_range["status"] == "clarify" and bad_range["missing_fields"] == ["time_hint"]

    independent = {
        "conversation_id": "dialogue-2",
        "source_types": ["transcript"],
    }
    point = await ask(opening, time_hint="第 480 秒", **independent)
    assert [ref["event_id"] for ref in point["citations"]] == ["4"]
    summary = await ask("总结主播发言", time_hint="第 7 分钟到第 9 分钟", **independent)
    assert {ref["event_id"] for ref in summary["citations"]} == {"4", "5"}
    ambiguous = await ask(follow_ups[0], **independent)
    assert ambiguous["status"] == "clarify" and not ambiguous["citations"]

    analysis_chat = {"conversation_id": "dialogue-3", "source_types": ["danmaku"]}
    topics = await ask("分析最近三分钟弹幕话题", **analysis_chat)
    assert topics["results"][0]["typed_output"]["topics"]
    await store.append(
        LiveEvent(
            **{
                **DATA["events"]["d1"],
                "room_id": "42",
                "event_id": "9100",
                "start_ms": 595000,
                "end_ms": 595001,
                "received_at_utc": anchor,
            }
        )
    )
    recent = await ask("现在大家还在讨论刚才提到的第一个话题吗？", **analysis_chat)
    assert "9100" in {ref["event_id"] for ref in recent["citations"]}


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
    with_memory = case in ("memory", "dialogue")
    modeled = case in ("draft", "compose") or with_memory
    redis = memory_redis() if with_memory else None
    if redis is not None:
        monkeypatch.setattr("app.services.container.connect_redis", AsyncMock(return_value=redis))
        redis.aclose = AsyncMock()
    if modeled:
        monkeypatch.setattr(
            "app.services.container.DeepSeekProvider",
            lambda settings: MemoryDraftModel() if with_memory else DraftModel(),
        )
    app = create_app(
        Settings(
            live_enabled=True,
            live_qa_enabled=True,
            live_analysis_enabled=True,
            live_drafts_enabled=modeled,
            database_url=database_url,
            deepseek_api_key=SecretStr("mock") if modeled else SecretStr(""),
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
                auth = request.headers["authorization"]
                assert auth == "Bearer caller" or (case == "memory" and auth == "Bearer other")
                return httpx.Response(
                    200,
                    json={
                        "success": True,
                        "data": {"userId": 17 if auth == "Bearer caller" else 18},
                    },
                )
            assert request.url.path == "/internal/copilot/v1/scope"
            assert request.headers["authorization"] == "Bearer mock-scope"
            params = json.loads(request.content)
            assert params["principal_id"] == "17" or case == "memory"
            result = test_scope.model_copy(update={"principal_id": params["principal_id"]})
            if with_memory:
                requested = params["source_types"]
                ranges = tuple(
                    t
                    for t in result.ranges
                    if (not requested or t.source_type in requested)
                    and (mode != "danmaku_only" or t.source_type == "danmaku")
                )
                result = result.model_copy(update={"ranges": ranges})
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
                if case == "dialogue":
                    await replay_dialogue(client, runtime, store, redis, anchor)
                    return
                if case == "memory":
                    assert redis is not None
                    conversation = {"conversation_id": "chat-1", "room_id": "42"}
                    initial = {**conversation, "message": "写两条关于 Redis 的弹幕"}
                    reply = (await client.post(CHAT, json=initial)).json()
                    assert reply["status"] == "ok"
                    redis.pipeline.return_value.expire.assert_any_call(
                        redis.pipeline.return_value.rpush.call_args.args[0], 1800
                    )

                    unrelated = {**conversation, "message": "主播何时提到 Redis"}
                    reply = (await client.post(CHAT, json=unrelated)).json()
                    assert reply["citations"] and reply["results"][0]["capability"] == "qa"
                    immediate = {**conversation, "message": "把第二条改得幽默一点"}
                    assert (await client.post(CHAT, json=immediate)).json()["status"] == "clarify"
                    revise = {**conversation, "message": "把之前生成的第二条弹幕改得幽默一点"}
                    cross_user = (
                        await client.post(
                            CHAT, json=revise, headers={"Authorization": "Bearer other"}
                        )
                    ).json()
                    assert cross_user["status"] == "clarify" and not cross_user["results"]

                    reply = await client.post(CHAT + "/stream", json=revise)
                    frames = [
                        json.loads(line[5:])
                        for line in reply.text.splitlines()
                        if line.startswith("data:")
                    ]
                    answer = next(frame["data"] for frame in frames if frame["event"] == "answer")
                    assert answer["status"] == "ok" and "工牌" in answer["answer"]

                    qa_chat = {**conversation, "conversation_id": "qa-chat"}
                    question = {
                        **qa_chat,
                        "message": "总结最近五分钟",
                        "source_types": ["transcript"],
                    }
                    reply = (await client.post(CHAT, json=question)).json()
                    assert "不推荐默认开启 Redis" in reply["answer"] and reply["citations"]
                    # Add the same statement elsewhere after the remembered answer.
                    duplicate = LiveEvent(
                        **{
                            **DATA["events"]["fixed"],
                            "room_id": "42",
                            "event_id": "30",
                            "start_ms": 350000,
                            "end_ms": 351000,
                            "received_at_utc": anchor,
                        }
                    )
                    await store.append(duplicate)
                    await store.append(
                        LiveEvent(
                            **{
                                **DATA["events"]["overlap"],
                                "room_id": "42",
                                "revision": 2,
                                "received_at_utc": anchor,
                                "op": "delete",
                                "text": None,
                            }
                        )
                    )
                    # The original event is beyond three timeline pages of 16 records.
                    await store.append_page(
                        test_scope.ranges[0],
                        tuple(
                            duplicate.model_copy(
                                update={
                                    "event_id": str(100 + i),
                                    "start_ms": 470000 + i * 100,
                                    "end_ms": 470001 + i * 100,
                                    "text": "附近的另一句转写。",
                                }
                            )
                            for i in range(49)
                        ),
                        "148",
                    )
                    follow_up = {**question, "message": "刚才提到的第二个看点是什么？"}
                    outcome = (await client.post(CHAT, json=follow_up)).json()
                    refs = outcome["citations"]
                    assert refs[0]["event_id"] == "4" and refs[0]["revision"] == 2
                    assert len(refs) <= 8 and all(c["event_id"] != "30" for c in refs)
                    assert "不推荐默认开启 Redis" in outcome["answer"]

                    first_point = {**question, "message": "刚才提到的第一个看点是什么？"}
                    new_time = {**first_point, "message": first_point["message"] + "查第350秒。"}
                    outcome = (await client.post(CHAT, json=new_time)).json()
                    assert [c["event_id"] for c in outcome["citations"]] == ["30"]
                    await store.append(
                        duplicate.model_copy(update={"revision": 3, "op": "delete", "text": None})
                    )
                    assert (await client.post(CHAT, json=first_point)).json()["status"] == "clarify"

                    audience_chat = {**conversation, "conversation_id": "audience-chat"}
                    await store.append(
                        LiveEvent(
                            **{
                                **DATA["events"]["d1"],
                                "room_id": "42",
                                "event_id": "9000",
                                "start_ms": 200000,
                                "end_ms": 200001,
                                "received_at_utc": anchor - timedelta(milliseconds=1),
                            }
                        )
                    )
                    about_redis = {
                        **audience_chat,
                        "message": "主播何时提到 Redis",
                        "time_hint": "最近五分钟",
                        "source_types": ["transcript"],
                    }
                    first = (await client.post(CHAT, json=about_redis)).json()
                    assert [c["event_id"] for c in first["citations"]] == ["4"]
                    reaction = {
                        **audience_chat,
                        "message": "那观众对此有什么评价？",
                        "source_types": ["danmaku"],
                    }
                    mode = "danmaku_only"
                    denied = (await client.post(CHAT, json=reaction)).json()
                    assert denied["status"] == "clarify" and not denied["citations"]
                    mode = ""
                    reply = (await client.post(CHAT, json=reaction)).json()
                    assert [(c["source_type"], c["event_id"]) for c in reply["citations"]] == [
                        ("danmaku", "9001")
                    ]
                    reply = (
                        await client.post(CHAT, json={**reaction, "time_hint": "过去十分钟"})
                    ).json()
                    assert {c["event_id"] for c in reply["citations"]} == {"9000", "9001"}
                    reply = (
                        await client.post(
                            CHAT, json={**reaction, "message": "那现在观众对此有什么评价？"}
                        )
                    ).json()
                    assert [c["event_id"] for c in reply["citations"]] == ["9001"]

                    redis.lrange.side_effect = RedisConnectionError("offline")
                    assert (await client.post(CHAT, json=revise)).json()["status"] == "clarify"
                    redis.pipeline.return_value.execute.side_effect = RedisConnectionError(
                        "offline"
                    )
                    assert (await client.post(CHAT, json=initial)).json()["status"] == "ok"
                    return
                if case == "compose":
                    payload = {
                        "message": "分析最近五分钟弹幕话题，照着气氛写一条弹幕",
                        "source_types": ["danmaku"],
                    }
                    missing = (await client.post(CHAT, json=payload)).json()
                    assert [r["status"] for r in missing["results"]] == ["partial", "skipped"]
                    target = test_scope.ranges[-1]
                    await store.append_page(target, (), "0", complete=True)
                    version = await store.version(target)
                    worker = WindowConsumer(store, test_scope, target)
                    changes = await store.changes("analysis", target, 0, 100)
                    await worker.process(changes, version, 0)
                    composed = (await client.post(CHAT, json=payload)).json()
                    analysis, draft = [r["typed_output"] for r in composed["results"]]
                    assert analysis["sentiment"] is None
                    assert "Redis" in draft["candidates"][0]["text"]
                    assert composed["status"] == "ok"
                    assert composed["usage"]["model_calls"] == 2
                    return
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


@pytest.mark.parametrize("case", ["qa", "analysis", "draft", "compose", "memory", "dialogue"])
async def test_migrated_entry_replay(monkeypatch, database_url, case):
    await do_replay(monkeypatch, database_url, case)
