"""Build extractive summaries from the authorized SQL projection of a closed broadcast."""

from collections.abc import Iterable
from hashlib import sha256

from app.live.context import contains_target
from app.live.contracts import (
    AccessScope,
    Coverage,
    EventRef,
    EventStore,
    Granularity,
    Interval,
    LiveEvent,
    Summary,
    Target,
)

_RULE = "time-segment-extracts-v1"
_TOPIC_MS = 300_000
_CHUNK_MS = 60_000
_PAGE_SIZE = 128
_MAX_PAGES = 64


def _sources(target: Target) -> dict:
    return target.model_dump(include=set(Coverage.model_fields) - {"covered", "missing"})


def _slice(target: Target, start: int, end: int) -> Target:
    return target.model_copy(update={"from_ms": start, "to_ms": end})


def _coverage(target: Target, known: Iterable[Interval], missing: Iterable[Interval]) -> Coverage:
    """Intersect with the window and subtract known omissions before reporting coverage."""
    gaps = tuple(missing)
    covered: list[tuple[int, int]] = []
    for interval in sorted(known, key=lambda i: i.start_ms):
        start = max(interval.start_ms, target.from_ms)
        end = min(interval.end_ms, target.to_ms)
        if start >= end:
            continue
        if covered and covered[-1][1] >= start:
            covered[-1] = (covered[-1][0], max(covered[-1][1], end))
        else:
            covered.append((start, end))
    for gap in gaps:
        covered = [
            (lo, hi)
            for start, end in covered
            for lo, hi in ((start, min(end, gap.start_ms)), (max(start, gap.end_ms), end))
            if lo < hi
        ]
    position = target.from_ms
    remainder = []
    for start, end in [*covered, (target.to_ms, target.to_ms)]:
        if position < start:
            remainder.append(Interval(start_ms=position, end_ms=start))
        position = end
    return Coverage(
        **_sources(target),
        covered=tuple(Interval(start_ms=a, end_ms=b) for a, b in covered),
        missing=tuple(remainder),
    )


def _partition(
    target: Target, events: tuple[LiveEvent, ...], step: int
) -> Iterable[tuple[Target, tuple[LiveEvent, ...]]]:
    """Use fixed time buckets, joining boundaries that would cut a raw event."""
    i = 0
    previous_end = target.from_ms
    while i < len(events):
        event = events[i]
        start = max(previous_end, event.start_ms // step * step)
        end = max(event.end_ms, min(target.to_ms, (event.start_ms // step + 1) * step))
        j = i + 1
        while j < len(events) and events[j].start_ms < end:
            following = events[j]
            end = max(
                end, following.end_ms, min(target.to_ms, (following.start_ms // step + 1) * step)
            )
            j += 1
        yield _slice(target, start, end), events[i:j]
        previous_end = end
        i = j


def _representative(events: tuple[LiveEvent, ...], limit: int) -> tuple[LiveEvent, ...]:
    if len(events) <= limit:
        return events
    return tuple(events[i * (len(events) - 1) // (limit - 1)] for i in range(limit))


def _summary(
    target: Target,
    granularity: Granularity,
    version: int,
    coverage: Coverage,
    evidence: tuple[LiveEvent, ...],
    children: tuple[Summary, ...] = (),
) -> Summary:
    label = {"chunk": "片段", "topic": "时间段", "session": "场次"}[granularity]
    title = f"{label}摘录 [{target.from_ms}, {target.to_ms}) 毫秒"
    if coverage.missing:
        title += " · 原文覆盖不完整"
    excerpts = [f"[{e.start_ms}, {e.end_ms}) {(e.text or '')[:160]}" for e in evidence]
    if not excerpts:
        excerpts.append("此范围暂无可引用原文")
    return Summary(
        target=target,
        granularity=granularity,
        summary_id=sha256(f"{_RULE}/{granularity}/{target.model_dump_json()}".encode()).hexdigest(),
        text="\n".join((title, *excerpts)),
        input_version=version,
        processed_through=version,
        coverage=coverage,
        evidence_refs=tuple(
            EventRef.model_validate(e.model_dump(include=set(EventRef.model_fields)))
            for e in evidence
        ),
        computation_version=_RULE,
        child_ids=tuple(item.summary_id for item in children),
    )


class SummaryBuilder:
    def __init__(self, store: EventStore):
        self.store = store

    async def refresh(self, scope: AccessScope, target: Target) -> tuple[Summary, ...]:
        """Publish chunk, time-segment and session levels for a single source."""
        if target.ended_at_utc is None:
            raise ValueError("summary requires a closed session")
        if not any(contains_target(grant, target) for grant in scope.ranges):
            raise PermissionError("summary target is outside the granted ranges")
        version = await self.store.version(target)
        existing = await self.store.snapshots(scope, target, version)
        summaries = tuple(
            item
            for item in existing
            if isinstance(item, Summary) and item.computation_version == _RULE
        )
        root = next(
            (item for item in summaries if item.granularity == "session" and item.target == target),
            None,
        )
        if root and not root.coverage.missing:
            # The root is published last. Its tree can be reused at the same content version.
            by_id = {item.summary_id: item for item in summaries}
            topics = [by_id.get(key) for key in root.child_ids]
            if all(topic is not None for topic in topics):
                child_ids = [key for topic in topics if topic for key in topic.child_ids]
                if all(key in by_id for key in child_ids):
                    return (
                        *[by_id[key] for key in child_ids],
                        *[topic for topic in topics if topic],
                        root,
                    )

        events: list[LiveEvent] = []
        omissions: list[Interval] = []
        cursor = None
        for _ in range(_MAX_PAGES):
            page = await self.store.range(scope, target, cursor, _PAGE_SIZE)
            if page.version.content_version != version.content_version:
                raise ValueError("stale inputs for summary")
            for event in page.items:
                if target.from_ms <= event.start_ms and event.end_ms <= target.to_ms:
                    events.append(event)
                else:
                    omissions.append(Interval(start_ms=event.start_ms, end_ms=event.end_ms))
            cursor = page.next_cursor
            if cursor is None:
                break
        if cursor is not None:
            omissions.append(
                Interval(
                    start_ms=max(target.from_ms, page.items[-1].start_ms),
                    end_ms=target.to_ms,
                )
            )

        def coverage_for(window: Target) -> Coverage:
            return _coverage(window, page.coverage.covered, (*page.coverage.missing, *omissions))

        # Build children before parents. The store rejects stale publications and
        # invalidates all snapshots on new revisions, including raced builds.
        output: list[Summary] = []
        segments: list[Summary] = []
        for segment, source in _partition(target, tuple(events), _TOPIC_MS):
            children = tuple(
                _summary(
                    chunk,
                    "chunk",
                    version.change_seq,
                    coverage_for(chunk),
                    _representative(rows, 3),
                )
                for chunk, rows in _partition(segment, source, _CHUNK_MS)
            )
            output.extend(children)
            topic = _summary(
                segment,
                "topic",
                version.change_seq,
                coverage_for(segment),
                _representative(source, 3),
                children,
            )
            output.append(topic)
            segments.append(topic)
        output.append(
            _summary(
                target,
                "session",
                version.change_seq,
                coverage_for(target),
                _representative(tuple(events), 5),
                tuple(segments),
            )
        )
        for item in output:
            await self.store.publish(item)
        return tuple(output)
