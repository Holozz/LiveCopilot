"""Resolve only the current request against trusted per-session grants."""

import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.core.time import utcnow
from app.live.contracts import AccessScope, LiveContext, LiveRequest, LiveResult, Target

from .followup import follow_up
from .time_hint import parse_time

MS = timedelta(milliseconds=1)


def _stamp(now: datetime) -> str:
    return now.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def contains_target(grant: Target, target: Target) -> bool:
    return (
        (grant.room_id, grant.live_session_id, grant.source_type, grant.started_at_utc)
        == (target.room_id, target.live_session_id, target.source_type, target.started_at_utc)
        and grant.from_ms <= target.from_ms
        and target.to_ms <= grant.to_ms
    )


class LiveContextProvider:
    def __init__(
        self,
        fetch_scope: Callable[[dict[str, object]], Awaitable[AccessScope]],
        *,
        clock: Callable[[], datetime] = utcnow,
    ):
        self.fetch_scope = fetch_scope
        self.clock = clock

    async def resolve(
        self, principal_id: str | None, request: LiveRequest, as_of: datetime, *, trace_id: str
    ) -> LiveContext | LiveResult:
        def clarify(field: str) -> LiveResult:
            return LiveResult(
                trace_id=trace_id,
                conversation_id=request.conversation_id,
                kind="CLARIFY",
                status="clarify",
                missing_fields=(field,),
                answer={
                    "time_hint": "请补充具体时间范围。",
                    "timezone": "请确认时区。",
                    "material": "请提供要处理的原文或具体发言。",
                    "live_session_ids": "请指定直播场次。",
                }[field],
            )

        denied = LiveResult(
            trace_id=trace_id,
            conversation_id=request.conversation_id,
            kind="REFUSE",
            status="refused",
            error_code="forbidden" if principal_id else "unauthenticated",
            answer="无权访问请求的内容。",
        )
        if not principal_id:
            return denied
        name = request.timezone or "Asia/Shanghai"
        try:
            zone = UTC if name == "UTC" else ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError):
            if name != "Asia/Shanghai":
                return clarify("timezone")
            zone = timezone(timedelta(hours=8))
        ids = request.live_session_ids
        sources = request.source_types
        reference = follow_up(request.message)
        conversational = request.conversation_id is not None and reference is not None
        audience = conversational and reference is not None and reference.kind == "audience"
        try:
            scope = await self.fetch_scope(
                dict(
                    principal_id=principal_id,
                    room_id=request.room_id,
                    live_session_ids=list(ids),
                    source_types=[] if audience else list(sources),
                    as_of=_stamp(as_of),
                )
            )
        except PermissionError:
            return denied
        except (ValueError, OSError):
            return LiveResult(
                trace_id=trace_id,
                conversation_id=request.conversation_id,
                kind="TASK",
                status="unavailable",
                error_code="unavailable",
                answer="权限服务暂不可用。",
            )
        if scope.principal_id != principal_id or scope.expires_at_utc <= max(as_of, self.clock()):
            return denied
        grants = [
            g
            for g in scope.ranges
            if (not request.room_id or g.room_id == request.room_id)
            and (not ids or g.live_session_id in ids)
            and (not sources or g.source_type in sources)
        ]
        if (request.room_id or sources or ids) and not grants:
            return denied
        if any(
            not any(g.live_session_id == sid and (not src or g.source_type == src) for g in grants)
            for sid in ids
            for src in (sources or (None,))
        ):
            return denied
        text = request.message
        direct = bool(re.fullmatch(r"(你好[，,！! ]*)?(你有什么功能|你能做什么)?[?？!！]*", text))
        if not conversational and (
            reference is not None
            or (
                ("刚才那条" in text or text.startswith(("他刚才", "她刚才", "上一条")))
                and not re.search("[：:]", text)
            )
        ):
            return clarify("material")
        try:
            timing = parse_time(
                request.time_hint or text,
                include_current=bool(request.time_hint) or conversational,
                include_just_now=bool(request.time_hint) or not conversational,
            )
        except ValueError:
            return clarify("time_hint")
        if request.time_hint and not timing.specified:
            return clarify("time_hint")
        lower = as_of - timedelta(minutes=timing.recent_minutes) if timing.recent_minutes else None
        offsets = timing.offsets
        if request.time_hint and timing.point_ms is not None:
            offsets = (timing.point_ms, timing.point_ms + 1)
        targets = []
        # Keep the original permission boundary for sentences crossing the
        # query start. Never grant access beyond the request's frozen anchor.
        allowed = []
        for g in grants:
            if timing.yesterday and g.started_at_utc.astimezone(zone).date() != as_of.astimezone(
                zone
            ).date() - timedelta(days=1):
                continue
            start = max(g.from_ms, (lower - g.started_at_utc) // MS) if lower else g.from_ms
            grant_end = min(g.to_ms, (as_of - g.started_at_utc) // MS)
            end = grant_end
            if offsets:
                start, end = max(start, offsets[0]), min(end, offsets[1])
            if start < end:
                allowed.append(g.model_copy(update=dict(to_ms=grant_end)))
                targets.append(g.model_copy(update=dict(from_ms=start, to_ms=end)))
        sessions = {(t.room_id, t.live_session_id) for t in targets}
        if direct:
            targets = []
            allowed = []
        elif len({t.room_id for t in targets}) > 1:
            return clarify("live_session_ids")
        elif not sessions and timing.specified and grants:
            return clarify("time_hint")
        elif not sessions or len(sessions) != max(1, len(set(ids))):
            return clarify("live_session_ids")
        elif any(
            not set(sources).issubset({t.source_type for t in targets if t.live_session_id == sid})
            for _, sid in sessions
        ):
            return denied
        if audience and not direct:
            # Source selection governs retrieval. The prior turn may need verification in another source.
            allowed = []
            for g in scope.ranges:
                if (g.room_id, g.live_session_id) in sessions:
                    end = min(g.to_ms, (as_of - g.started_at_utc) // MS)
                    if g.from_ms < end:
                        allowed.append(g.model_copy(update={"to_ms": end}))
        return LiveContext(
            trace_id=trace_id,
            conversation_id=request.conversation_id,
            scope=scope.model_copy(update={"ranges": tuple(allowed)}),
            as_of=as_of,
            timezone=name,
            targets=tuple(targets),
            explicit_time=timing.specified,
            time_point_ms=timing.point_ms,
        )

    async def recheck(self, scope: AccessScope, targets: tuple[Target, ...]) -> bool:
        if (
            scope.expires_at_utc <= self.clock()
            or not targets
            or not all(any(contains_target(g, t) for g in scope.ranges) for t in targets)
        ):
            return False
        try:
            fresh = await self.fetch_scope(
                dict(
                    principal_id=scope.principal_id,
                    room_id=targets[0].room_id,
                    live_session_ids=sorted({t.live_session_id for t in targets}),
                    source_types=sorted({g.source_type for g in scope.ranges}),
                    as_of=_stamp(self.clock()),
                )
            )
        except (ValueError, OSError):
            return False
        return (
            fresh.principal_id == scope.principal_id
            and fresh.authz_version == scope.authz_version
            and min(fresh.expires_at_utc, scope.expires_at_utc) > self.clock()
            and all(any(contains_target(g, t) for g in fresh.ranges) for t in scope.ranges)
        )
