"""Check the independent hand labels, without importing app.live."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[3] / "eval/live_baseline/replay.json"
REPLAY = json.loads(DATA.read_text(encoding="utf-8"))
CASES = REPLAY["cases"]


def test_entry_coverage() -> None:
    ids = {case["case_id"] for case in CASES}
    assert len(ids) == len(CASES)
    assert {
        "recent",
        "analysis_draft",
        "pronoun",
        "rewrite_missing",
        "associate",
        "yesterday",
        "direct",
        "unauthorized",
    } <= ids


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["case_id"])
def test_evidence_and_plan(case: dict) -> None:
    expected = case["expected"]
    tasks = expected["tasks"]
    assert bool(tasks) == (expected["kind"] == "TASK")
    seen = set()
    for name, (capability, *parents) in tasks.items():
        assert capability in {"analysis", "qa", "draft"}
        assert set(parents) <= seen
        seen.add(name)

    sequence = REPLAY["sequences"][case["sequence"]]
    allow = set(expected["allow"])
    assert allow.isdisjoint(expected["forbid"])
    assert allow.union(expected["forbid"]) == set(sequence)
    assert len(allow) == len(expected["allow"])
    if not tasks:
        assert not allow

    request = case["request"]
    as_of = datetime.fromisoformat(REPLAY["anchors"][case["anchor"]])
    active = {}
    counts = []
    for alias in sequence:
        event = REPLAY["events"][alias]
        sid, source = event["live_session_id"], event["source_type"]
        session = REPLAY["sessions"][sid]
        key = (session["room_id"], sid, source, event["event_id"])
        assert 0 <= event["start_ms"] < event["end_ms"]
        assert bool(event["text"]) == (event["op"] == "upsert")
        assert datetime.fromisoformat(event["received_at_utc"]).utcoffset() == timedelta(0)
        if key not in active or event["revision"] > active[key]["revision"]:
            active[key] = event
        counts.append(
            sum(e["source_type"] == "danmaku" and e["op"] == "upsert" for e in active.values())
        )

    if "counts_after_each" in expected:
        assert counts == expected["counts_after_each"]
    if "count" in expected:
        assert counts[-1] == expected["count"]

    visible = set()
    for alias in sequence:
        event = REPLAY["events"][alias]
        sid, source = event["live_session_id"], event["source_type"]
        session = REPLAY["sessions"][sid]
        room = session["room_id"]
        key = (room, sid, source, event["event_id"])
        if event != active[key] or event["op"] == "delete":
            continue
        if request.get("room_id", room) != room or sid not in request.get(
            "live_session_ids", [sid]
        ):
            continue
        if source not in request.get("source_types", [source]):
            continue
        start, end = event["start_ms"], event["end_ms"]
        if datetime.fromisoformat(session["started_at_utc"]) + timedelta(milliseconds=end) > as_of:
            continue
        if "window" in expected:
            lo, hi = expected["window"]
            if not (start < hi and end > lo):
                continue
        ranges = REPLAY["grants"][case.get("recheck_grant", case["grant"])]
        if any(
            s == sid and t == source and left <= start and end <= right
            for s, t, left, right in ranges
        ):
            visible.add(alias)
    assert allow <= visible
    if case["case_id"] in {"recent", "clipped", "empty", "index_recovery", "compare", "yesterday"}:
        assert visible == allow
