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
from app.retrieval.tokenizer import tokenize

_LEGACY_RULE = "time-segment-extracts-v1"
_RULE = "lexical-topic-extracts-v2"
_TOPIC_MS = 300_000
_MIN_TOPIC_MS = 30_000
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


def _topics(
    target: Target, events: tuple[LiveEvent, ...], *, content_based: bool
) -> Iterable[tuple[Target, tuple[LiveEvent, ...], bool]]:
    """Split time buckets on a lexical change confirmed by consecutive records."""
    for window, rows in _partition(target, events, _TOPIC_MS):
        if not content_based or len(rows) < 4:
            yield window, rows, False
            continue
        terms = [
            {term for term in tokenize((row.text or "")[:160]) if len(term) > 1 and term.isalnum()}
            for row in rows
        ]
        start = 0
        latest_end = rows[0].end_ms
        previous_boundary = window.from_ms
        boundaries = [0]
        for i in range(1, len(rows) - 1):
            point = rows[i].start_ms
            if (
                i - start >= 2
                and latest_end <= point
                and previous_boundary + _MIN_TOPIC_MS <= point <= window.to_ms - _MIN_TOPIC_MS
            ):
                before = terms[i - 2] & terms[i - 1]
                after = terms[i] & terms[i + 1]
                if before and after and terms[i - 1].isdisjoint(terms[i]):
                    boundaries.append(i)
                    start = i
                    previous_boundary = point
            latest_end = max(latest_end, rows[i].end_ms)
        end = len(rows)
        for left, right in zip(boundaries, [*boundaries[1:], end], strict=True):
            lower = rows[left].start_ms if left else window.from_ms
            upper = rows[right].start_ms if right < end else window.to_ms
            yield _slice(window, lower, upper), rows[left:right], len(boundaries) > 1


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
    *,
    rule: str,
    lexical_split: bool = False,
) -> Summary:
    label = {"chunk": "片段", "topic": "时间段", "session": "场次"}[granularity]
    if lexical_split:
        label = "话题段（按词项切分）"
    title = f"{label}摘录 [{target.from_ms}, {target.to_ms}) 毫秒"
    if coverage.missing:
        title += " · 原文覆盖不完整"
    excerpts = [f"[{e.start_ms}, {e.end_ms}) {(e.text or '')[:160]}" for e in evidence]
    if not excerpts:
        excerpts.append("此范围暂无可引用原文")
    return Summary(
        target=target,
        granularity=granularity,
        summary_id=sha256(f"{rule}/{granularity}/{target.model_dump_json()}".encode()).hexdigest(),
        text="\n".join((title, *excerpts)),
        input_version=version,
        processed_through=version,
        coverage=coverage,
        evidence_refs=tuple(
            EventRef.model_validate(e.model_dump(include=set(EventRef.model_fields)))
            for e in evidence
        ),
        computation_version=rule,
        child_ids=tuple(item.summary_id for item in children),
    )


class SummaryBuilder:
    def __init__(self, store: EventStore):
        self.store = store

    async def refresh(self, scope: AccessScope, target: Target) -> tuple[Summary, ...]:
        """Publish chunk, topic and session levels for a single source."""
        if target.ended_at_utc is None:
            raise ValueError("summary requires a closed session")
        if not any(contains_target(grant, target) for grant in scope.ranges):
            raise PermissionError("summary target is outside the granted ranges")
        version = await self.store.version(target)
        existing = await self.store.snapshots(scope, target, version)
        prior_rules = {item.computation_version for item in existing if isinstance(item, Summary)}
        # SQL drops all snapshots together when content changes. Reuse existing
        # legacy generations until then so the reader never sees two trees at once.
        rule = _LEGACY_RULE if _LEGACY_RULE in prior_rules and _RULE not in prior_rules else _RULE
        summaries = tuple(
            item
            for item in existing
            if isinstance(item, Summary) and item.computation_version == rule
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
        for segment, source, lexical_split in _topics(
            target, tuple(events), content_based=rule != _LEGACY_RULE
        ):
            children = tuple(
                _summary(
                    chunk,
                    "chunk",
                    version.change_seq,
                    coverage_for(chunk),
                    _representative(rows, 3),
                    rule=rule,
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
                rule=rule,
                lexical_split=lexical_split,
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
                rule=rule,
            )
        )
        for item in output:
            await self.store.publish(item)
        return tuple(output)
