"""Event-time danmaku aggregation. One consumer per scheduled, authorized window.

T14 provides the service scope and a fresh target at each tick. Publish before
acknowledging the returned sequence with consumer name "analysis". Refresh even
on idle ticks: the trailing window can move without a new message.
"""

import asyncio
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

from app.live.contracts import (
    AccessScope,
    Analysis,
    Budget,
    Change,
    EventRef,
    EventStore,
    LiveCitation,
    LiveContext,
    LiveEvent,
    ScopeVersion,
    Target,
    TaskInput,
    TaskResult,
    TaskSpec,
    WarningCode,
    Window,
)

Messages = tuple[LiveEvent, ...]
Topics = tuple[str, ...]
TopicFn = Callable[[Messages], Awaitable[Topics]]
SentimentFn = Callable[[Messages], Awaitable[str]]
SpecialFn = Callable[[Analysis], Awaitable[Topics]]


@dataclass(frozen=True)
class WindowStats:
    """Observed rates, not extrapolations. Seconds are relative to session start."""

    count: int
    frequency_per_second: float
    peak_second: int | None
    peak_count: int
    keywords: Topics


def statistics(target: Target, items: Messages) -> WindowStats:
    seconds: Counter[int] = Counter()
    words: Counter[str] = Counter()
    for msg in items:
        seconds[msg.start_ms // 1000] += 1
        # Literal terms only. This fallback is not a topic clustering algorithm.
        words.update(re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+", msg.text or ""))
    peak_count = max(seconds.values(), default=0)
    peak = min((s for s, n in seconds.items() if n == peak_count), default=None)
    return WindowStats(
        len(items),
        len(items) * 1000 / (target.to_ms - target.from_ms),
        peak,
        peak_count,
        tuple(term for term, _ in words.most_common(5)),
    )


def _ref(msg: LiveEvent) -> EventRef:
    return EventRef(
        room_id=msg.room_id,
        live_session_id=msg.live_session_id,
        source_type=msg.source_type,
        event_id=msg.event_id,
        revision=msg.revision,
    )


def _topics(values: Topics) -> Topics:
    if (
        not isinstance(values, tuple)
        or not values
        or not all(isinstance(s, str) and s.strip() for s in values)
    ):
        raise ValueError("expected non-empty topics")
    return values


class WindowConsumer:
    """Rebuild the bounded event-time range from the revisioned SQL projection.

    All session changes invalidate T05 snapshots, including other sources.
    Never infer a complete window from a suffix of the change log.
    """

    def __init__(
        self,
        store: EventStore,
        scope: AccessScope,
        target: Target,
        *,
        window_ms: int = 300_000,
        semantic: TopicFn | None = None,
        sentiment: SentimentFn | None = None,
        timeout_seconds: float = 3.0,
    ):
        if target.source_type != "danmaku" or window_ms <= 0 or timeout_seconds <= 0:
            raise ValueError("expected danmaku and positive limits")
        self.target = target.model_copy(
            update={"from_ms": max(target.from_ms, target.to_ms - window_ms)}
        )
        self.scope = scope
        self.store = store
        self.semantic = semantic
        self.sentiment = sentiment
        self.timeout_seconds = timeout_seconds
        self.last_stats: WindowStats | None = None

    async def _topics(self, items: Messages) -> Topics:
        if not self.semantic or not items:
            return ()
        try:
            async with asyncio.timeout(self.timeout_seconds):
                return _topics(await self.semantic(items))
        except Exception:
            return ()

    async def _sentiment(self, items: Messages) -> str | None:
        if not self.sentiment or not items:
            return None
        try:
            async with asyncio.timeout(self.timeout_seconds):
                value = await self.sentiment(items)
                return value.strip() if isinstance(value, str) and value.strip() else None
        except Exception:
            return None

    async def process(
        self, changes: tuple[Change, ...], version: ScopeVersion, progress: int
    ) -> int:
        t = self.target
        self.last_stats = None
        if (version.room_id, version.live_session_id) != (
            t.room_id,
            t.live_session_id,
        ) or progress < 0:
            raise ValueError("invalid session or progress")
        # Validate continuity, including any backlog beyond this delivery batch.
        seq = progress
        while True:
            for change in changes:
                event = change.event
                if (event.room_id, event.live_session_id) != (
                    t.room_id,
                    t.live_session_id,
                ) or change.change_seq != seq + 1:
                    raise ValueError("change gap or wrong session")
                seq += 1
            if seq == version.change_seq:
                break
            if seq > version.change_seq or not changes:
                raise ValueError("incomplete change history")
            changes = await self.store.changes(
                "analysis", t, seq, min(256, version.change_seq - seq)
            )

        cursor = None
        messages: list[LiveEvent] = []
        while True:
            page = await self.store.range(self.scope, t, cursor, 256)
            if page.version.change_seq != seq:
                raise ValueError("stale window version")
            messages.extend(
                m for m in page.items if t.from_ms <= m.start_ms and m.end_ms <= t.to_ms
            )
            cursor = page.next_cursor
            if cursor is None:
                break
        items = tuple(messages)
        async with asyncio.TaskGroup() as group:
            topic_job = group.create_task(self._topics(items))
            mood_job = group.create_task(self._sentiment(items))
            stats = await asyncio.to_thread(statistics, t, items)
        topics = topic_job.result()
        mood = mood_job.result()
        method = "danmaku-v1"
        if self.semantic and items:
            method += "+cluster" if topics else "+cluster_failed"
        if self.sentiment and items:
            method += "+sentiment" if mood else "+sentiment_failed"
        analysis = Analysis(
            window=t,
            message_count=stats.count,
            topics=topics or stats.keywords,
            sentiment=mood,
            processed_through=seq,
            coverage=page.coverage,
        )
        snapshot = Window(
            target=t,
            granularity="event",
            input_version=seq,
            processed_through=seq,
            coverage=page.coverage,
            evidence_refs=tuple(_ref(m) for m in items[:3]),
            computation_version=method,
            analysis=analysis,
        )
        await self.store.publish(snapshot)
        self.last_stats = stats
        return seq


class AnalysisHandler:
    """Prefer a published window, with an optional bounded read for live requests."""

    def __init__(
        self,
        store: EventStore,
        *,
        special: Mapping[str, SpecialFn] | None = None,
        read_live: bool = False,
    ):
        self.store = store
        self.special = dict(special or {})
        self.read_live = read_live

    async def _observe(
        self, scope: AccessScope, target: Target, version: ScopeVersion, budget: Budget
    ) -> tuple[Window | None, WarningCode | None]:
        ticket = await budget.reserve("tool")
        if ticket is None:
            return None, "budget_exhausted"
        try:
            async with asyncio.timeout(budget.remaining_seconds()):
                page = await self.store.range(scope, target, None, 1000)
        except TimeoutError:
            return None, "timeout"
        finally:
            await budget.settle(ticket)
        if page.version.change_seq != version.change_seq:
            return None, "stale_evidence"
        if page.next_cursor:
            return None, "partial_coverage"
        items = tuple(
            e for e in page.items if target.from_ms <= e.start_ms and e.end_ms <= target.to_ms
        )
        observed = statistics(target, items)
        return Window(
            target=target,
            granularity="event",
            input_version=version.change_seq,
            processed_through=version.change_seq,
            coverage=page.coverage,
            evidence_refs=tuple(_ref(e) for e in items[:3]),
            computation_version="danmaku-v1",
            analysis=Analysis(
                window=target,
                message_count=observed.count,
                topics=observed.keywords,
                processed_through=version.change_seq,
                coverage=page.coverage,
            ),
        ), None

    async def __call__(
        self, task: TaskSpec, context: LiveContext, inputs: tuple[TaskInput, ...], budget: Budget
    ) -> TaskResult:
        base = TaskResult(
            task_id=task.task_id,
            capability="analysis",
            status="unavailable",
            error_code="unavailable",
        )
        if task.capability != "analysis" or len(task.targets) != 1:
            return base.model_copy(update={"error_code": "unsupported"})
        t = task.targets[0]
        if (
            t.source_type != "danmaku"
            or t not in context.targets
            or not any(
                g.room_id == t.room_id
                and g.live_session_id == t.live_session_id
                and g.source_type == "danmaku"
                and g.started_at_utc == t.started_at_utc
                and g.from_ms <= t.from_ms
                and t.to_ms <= g.to_ms
                for g in context.scope.ranges
            )
        ):
            return base.model_copy(update={"error_code": "forbidden"})
        try:
            version = await self.store.version(t)
            windows = await self.store.snapshots(context.scope, t, version)
            match = next(
                (
                    w
                    for w in windows
                    if isinstance(w, Window)
                    and w.target == t
                    and w.input_version == version.change_seq
                    and w.processed_through == version.change_seq
                    and w.computation_version.partition("+")[0] == "danmaku-v1"
                ),
                None,
            )
            if match is None:
                if not self.read_live:
                    return base
                match, warning = await self._observe(context.scope, t, version, budget)
                if match is None:
                    return base.model_copy(update={"warnings": (warning,)}) if warning else base
            sample = await self.store.verify(context.scope, match.evidence_refs)
        except PermissionError:
            return base.model_copy(update={"error_code": "forbidden"})
        if tuple(_ref(m) for m in sample) != match.evidence_refs:
            return base.model_copy(update={"warnings": ("stale_evidence",)})
        warnings: list[WarningCode] = []
        if match.coverage.missing:
            warnings.append("partial_coverage")
        if "_failed" in match.computation_version:
            warnings.append("degraded")
        out = match.analysis
        if (
            ("情感" in task.goal or "情绪" in task.goal)
            and "+sentiment" not in match.computation_version
            or "聚类" in task.goal
            and "+cluster" not in match.computation_version
        ):
            warnings.append("unsupported")
        tool = self.special.get(task.goal)
        if tool:
            ticket = await budget.reserve("tool")
            if ticket is None:
                warnings.append("budget_exhausted")
            else:
                try:
                    async with asyncio.timeout(budget.remaining_seconds()):
                        out = out.model_copy(update={"topics": _topics(await tool(out))})
                except Exception:
                    warnings.append("degraded")
                finally:
                    await budget.settle(ticket)
        if (await self.store.version(t)).change_seq != version.change_seq:
            return base.model_copy(update={"warnings": ("stale_evidence",)})
        refs = tuple(
            LiveCitation(
                **_ref(m).model_dump(),
                start_ms=m.start_ms,
                end_ms=m.end_ms,
                claim_id=task.task_id,
                evidence_id=f"danmaku:{m.room_id}:{m.live_session_id}:{m.event_id}:{m.revision}",
            )
            for m in sample
        )
        return TaskResult(
            task_id=task.task_id,
            capability="analysis",
            status="partial" if warnings else "ok",
            typed_output=out,
            evidence_refs=refs,
            warnings=tuple(warnings),
        )
