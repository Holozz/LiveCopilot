from datetime import timedelta
from unittest.mock import AsyncMock

import pytest

from app.live.context import LiveContextProvider
from app.live.contracts import LiveContext, LiveRequest
from tests.live.shared.fakes import AS_OF, DANMAKU, SCOPE, Clock


@pytest.mark.parametrize(
    "principal,fields,kind",
    [
        (None, {}, "REFUSE"),
        ("7", {}, "REFUSE"),
        ("17", {"room_id": "43"}, "REFUSE"),
        ("17", {"live_session_ids": ["501", "502"]}, "REFUSE"),
        ("17", {"source_types": ["interaction"]}, "REFUSE"),
        ("17", {"message": "刚才那条再幽默一点"}, "CLARIFY"),
        ("17", {"message": "他刚才为什么这么说"}, "CLARIFY"),
        ("17", {"time_hint": "未知"}, "CLARIFY"),
    ],
)
async def test_rejections(principal, fields, kind):
    fetch = AsyncMock(return_value=SCOPE)
    provider = LiveContextProvider(fetch, clock=Clock().now)
    req = LiveRequest.model_validate({"message": "总结", **fields})
    result = await provider.resolve(principal, req, AS_OF, trace_id="t")
    assert result.kind == kind
    assert fetch.await_count == int(principal is not None)


async def test_range_version_and_expiry():
    clock = Clock()
    fetch = AsyncMock(return_value=SCOPE)
    provider = LiveContextProvider(fetch, clock=clock.now)
    ctx = await provider.resolve(
        "17", LiveRequest(message="总结最近五分钟", source_types=("danmaku",)), AS_OF, trace_id="t"
    )
    assert ctx.targets == (DANMAKU.model_copy(update=dict(from_ms=300000)),)
    assert await provider.recheck(ctx.scope, ctx.targets)
    fetch.return_value = SCOPE.model_copy(update=dict(authz_version="v2"))
    assert not await provider.recheck(ctx.scope, ctx.targets)
    clock.advance(60)
    assert not await provider.recheck(ctx.scope, ctx.targets)
    assert fetch.await_count == 3


async def test_yesterday():
    now = AS_OF + timedelta(hours=7)
    scope = SCOPE.model_copy(update=dict(expires_at_utc=now + timedelta(minutes=1)))
    fetch = AsyncMock(return_value=scope)
    provider = LiveContextProvider(fetch, clock=lambda: now)
    req = LiveRequest(message="总结昨天那场", room_id="42")
    assert isinstance(await provider.resolve("17", req, now, trace_id="t"), LiveContext)
    fetch.return_value = scope.model_copy(
        update=dict(ranges=(*scope.ranges, DANMAKU.model_copy(update=dict(live_session_id="502"))))
    )
    assert (await provider.resolve("17", req, now, trace_id="t")).kind == "CLARIFY"
