import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.live.contracts import (
    AccessScope,
    Answer,
    Limits,
    LiveEvent,
    LiveRequest,
    LiveResult,
    SearchSpec,
    TaskResult,
    TaskSpec,
)
from tests.live.shared.fakes import AS_OF, CONTEXT, DANMAKU, HANDLERS, SCOPE, Clock

DOCS = Path(__file__).resolve().parents[3] / "docs/live-contracts"


def sample(name):
    return json.loads((DOCS / f"{name}.json").read_text(encoding="utf-8"))


def test_wire_samples():
    chat = sample("chat")
    stream = sample("stream")
    assert stream["request"] == chat["request"]
    assert LiveRequest.model_validate(chat["request"]).timezone == "Asia/Shanghai"
    with pytest.raises(ValidationError):
        LiveRequest.model_validate(chat["invalid_request"])
    for scenario, frames in (("ok", stream["ok"]), ("refused", stream["revoked"])):
        result = LiveResult.model_validate(chat[scenario])
        assert result.model_dump(mode="json") == frames[-2]["data"]
        tokens = "".join(f["text"] for f in frames if f["event"] == "token")
        assert tokens == (result.answer if scenario == "ok" else "")
    scope = AccessScope.model_validate(sample("scope")["ok"]["data"])
    assert scope.ranges == (DANMAKU,)
    assert AccessScope.model_validate_json(scope.model_dump_json()) == scope


@pytest.mark.parametrize(
    "field", ["authz_version", "principal_id", "user_id", "scope", "confirm_action_id"]
)
def test_no_client_identity_override(field):
    with pytest.raises(ValidationError):
        LiveRequest(message="你好", **{field: "1"})


def test_source_and_interval_validation():
    for patch in (
        {"from_ms": 600000},
        {"to_ms": 600001},
        {"to_ms": 1.5},
        {"source_type": "vector"},
        {"started_at_utc": "2026-12-12T10:00:00"},
        {"room_id": 42},
    ):
        with pytest.raises(ValidationError):
            type(DANMAKU).model_validate(DANMAKU.model_dump() | patch)


def test_replay_and_distinct_sessions():
    page = sample("messages")
    events = []
    for key in ("ok", "last"):
        message = page[key]["data"]["items"][0]
        events.append(
            LiveEvent(
                room_id=message["room_id"],
                live_session_id=message["live_session_id"],
                source_type="danmaku",
                event_id=message["message_id"],
                revision=1,
                start_ms=300123,
                end_ms=300124,
                received_at_utc=AS_OF,
                op="upsert",
                text=message["text"],
            )
        )
    other = events[0].model_copy(update={"live_session_id": "502"})
    assert len(set([*events, events[0], other])) == 3
    with pytest.raises(ValidationError):
        LiveEvent.model_validate(events[0].model_dump() | {"op": "delete"})


def test_search_slots():
    spec = SearchSpec(operation="range", targets=(DANMAKU,))
    assert spec.query is spec.anchor_event is None
    for op in ("neighbors", "associate", "hybrid"):
        with pytest.raises(ValidationError):
            SearchSpec(operation=op, targets=(DANMAKU,))
    with pytest.raises(ValidationError):
        Limits(sparse_k=1, dense_k=1, fusion_k=1, rerank_n=2)


def test_failure_states_and_outputs():
    for status in ("failed", "unavailable", "empty", "skipped", "cancelled"):
        result = TaskResult(task_id="a1", capability="analysis", status=status)
        assert TaskResult.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError):
        TaskResult(task_id="d", capability="draft", status="ok", typed_output=Answer(text="x"))
    with pytest.raises(ValidationError):
        LiveResult(kind="REFUSE", status="refused", answer="", trace_id="t", results=(result,))


async def test_shared_fakes():
    clock = Clock()
    clock.advance(60)
    assert clock.now() == SCOPE.expires_at_utc
    for capability, handler in HANDLERS.items():
        task = TaskSpec(task_id="x", capability=capability, goal="测试", targets=(DANMAKU,))
        result = await handler(task, CONTEXT, (), None)
        assert TaskResult.model_validate_json(result.model_dump_json()) == result
