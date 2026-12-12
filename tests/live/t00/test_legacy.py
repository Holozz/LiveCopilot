"""Freeze the offline customer-service wire format without storing IDs or timings."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sse_starlette.sse import AppStatus

from app.config.settings import clear_settings_cache
from app.main import create_app
from app.schemas.chat import ChatRequest

DATA = Path(__file__).resolve().parents[3] / "eval/live_baseline/legacy.json"
SNAPSHOT = json.loads(DATA.read_text(encoding="utf-8"))


def _shape(body: dict, schema: dict) -> None:
    assert body.keys() == schema.keys()
    for key, expected in schema.items():
        if isinstance(expected, dict):
            _shape(body[key], expected)
        else:
            assert type(body[key]).__name__ in expected.split("|"), key


def test_old_json_and_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    # sse-starlette 2.x otherwise reuses the previous TestClient's event loop.
    monkeypatch.setattr(AppStatus, "should_exit_event", None)
    clear_settings_cache()
    with TestClient(create_app()) as client:
        for name in ("injection", "greeting"):
            case = SNAPSHOT[name]
            response = client.post(SNAPSHOT["chat"], json=case["request"])
            assert response.status_code == 200
            body = response.json()
            _shape(body, SNAPSHOT["fields"])
            assert body["answer"] and body["session_id"]
            assert body["trace_id"] == response.headers["x-trace-id"]
            assert case["expected"].items() <= body.items()

        invalid = SNAPSHOT["invalid"]
        error = client.post(SNAPSHOT["chat"], json=invalid["request"])
        assert error.status_code == invalid["status"]
        assert error.json()["error_code"] == invalid["error_code"]
        assert error.json()["trace_id"]

        greeting = SNAPSHOT["greeting"]
        with client.stream("POST", SNAPSHOT["stream"], json=greeting["request"]) as stream:
            assert stream.status_code == 200
            frames = [json.loads(s[5:]) for s in stream.iter_lines() if s.startswith("data:")]
        events = [f["node"] if f["event"] == "node" else f["event"] for f in frames]
        # Token count varies with answer length. All tokens must stay contiguous.
        tokens = [f["text"] for f in frames if f["event"] == "token"]
        assert tokens and events == greeting["events"][:-3] + ["token"] * len(tokens) + [
            "answer",
            "done",
        ]
        final = frames[-2]["data"]
        _shape(final, SNAPSHOT["fields"])
        assert final["trace_id"] == frames[0]["trace_id"] == frames[-1]["trace_id"]
        assert "".join(tokens) == final["answer"] == body["answer"]
        assert greeting["expected"].items() <= final.items()


def test_old_confirmation_binding() -> None:
    clear_settings_cache()
    case = SNAPSHOT["confirmation"]
    app = create_app()
    with TestClient(app) as client:
        response = client.post(SNAPSHOT["chat"], json=case["request"])
        assert response.status_code == 200
        body = response.json()
        _shape(body, SNAPSHOT["fields"])
        action = body["pending_action"]
        assert case["expected"].items() <= action.items()
        assert isinstance(action["action_id"], str) and action["action_id"]
        assert action["summary"] and action["tool_name"] not in action["summary"]
        confirm = dict(
            case["confirm"], session_id=body["session_id"], confirm_action_id=action["action_id"]
        )
        for overrides in case["forged"]:
            denied = client.post(SNAPSHOT["chat"], json=confirm | overrides)
            assert denied.status_code == case["status"]
            assert denied.json()["error_code"] == case["error_code"]
        # Resolve a valid confirmation without executing the destructive tool.
        service = app.state.container.chat_service
        accepted = service._resolve_confirmation(ChatRequest(**confirm), body["session_id"])
        assert accepted.model_dump(mode="json") == action
