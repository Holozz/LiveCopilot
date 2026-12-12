"""Exercise the architecture on baseline routes without asserting any real business answers."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.live.context import LiveContextProvider
from app.live.contracts import AccessScope, LiveRequest, LiveResult, Target
from app.live.orchestration import LiveGraph
from app.providers.fake import OfflineLLMProvider
from tests.live.shared.fakes import HANDLERS

DATA = json.loads(
    (Path(__file__).parents[3] / "eval/live_baseline/replay.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda c: c["case_id"])
async def test_routes(case):
    expected = case["expected"]
    as_of = datetime.fromisoformat(DATA["anchors"][case["anchor"]])
    ranges = tuple(
        Target(
            **DATA["sessions"][sid],
            live_session_id=sid,
            source_type=source,
            from_ms=start,
            to_ms=end,
        )
        for sid, source, start, end in DATA["grants"][case["grant"]]
    )
    scope = AccessScope(
        principal_id="7",
        authz_version="v1",
        ranges=ranges,
        expires_at_utc=as_of + timedelta(minutes=1),
    )
    fetch = AsyncMock(return_value=scope)
    provider = LiveContextProvider(fetch, clock=lambda: as_of)
    req = LiveRequest.model_validate(case["request"])
    ctx = await provider.resolve("7", req, as_of, trace_id="replay")
    if isinstance(ctx, LiveResult):
        assert ctx.kind == expected["kind"]
        return
    if case["case_id"] == "revoked":
        fetch.return_value = scope.model_copy(update={"ranges": ()})
        assert not await provider.recheck(ctx.scope, ctx.targets)
        return
    if "window" in expected:
        assert all([t.from_ms, t.to_ms] == expected["window"] for t in ctx.targets)
    result = await LiveGraph(OfflineLLMProvider()).run(ctx, req, HANDLERS)
    assert result.kind == expected["kind"]
    assert sorted(r.capability for r in result.results) == sorted(
        v[0] for v in expected.get("tasks", {}).values()
    )
