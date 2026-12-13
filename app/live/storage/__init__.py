"""Durable SQL projection. One write lock per session covers sequence allocation and publication."""

import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from hashlib import sha256
from typing import Literal

from sqlalchemy import and_, delete, insert, or_, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from app.core.time import utcnow
from app.live.contracts import (
    AccessScope,
    Change,
    Coverage,
    EventPage,
    EventRef,
    Interval,
    LiveEvent,
    ScopeVersion,
    Session,
    Source,
    Summary,
    Target,
    Window,
)

from .schema import (
    changes as log,
    events,
    metadata as metadata,
    offsets,
    sessions,
    snapshots as cache,
    sources,
)

Outcome = Literal["applied", "duplicate", "conflict", "stale"]


def _session(obj: Session) -> dict[str, str]:
    return {"room_id": obj.room_id, "live_session_id": obj.live_session_id}


def _source(obj: Source) -> dict[str, str]:
    return {**_session(obj), "source_type": obj.source_type}


def _ref(obj: EventRef) -> EventRef:
    return EventRef(
        **_session(obj), source_type=obj.source_type, event_id=obj.event_id, revision=obj.revision
    )


def _allowed(scope: AccessScope, source: Source, start: int, end: int) -> bool:
    return any(
        _source(t) == _source(source) and t.from_ms <= start and end <= t.to_ms
        for t in scope.ranges
    )


def _coverage(interval: Target, until: int) -> Coverage:
    cut = min(interval.to_ms, max(interval.from_ms, until))
    return Coverage(
        **_session(interval),
        source_type=interval.source_type,
        covered=(Interval(start_ms=interval.from_ms, end_ms=cut),)
        if cut > interval.from_ms
        else (),
        missing=(Interval(start_ms=cut, end_ms=interval.to_ms),) if cut < interval.to_ms else (),
    )


class SqlEventStore:
    def __init__(
        self,
        engine: AsyncEngine,
        *,
        clock: Callable[[], datetime] = utcnow,
        index_version: str | None = None,
    ):
        self.engine = engine
        self.clock = clock
        self.index_version = index_version
        self._index_consumer = f"index:{index_version}" if index_version else "index"

    @asynccontextmanager
    async def _read(self) -> AsyncIterator[AsyncConnection]:
        async with self.engine.connect() as c:
            if c.dialect.name == "sqlite":
                await c.exec_driver_sql("BEGIN")
            else:
                await c.execution_options(isolation_level="REPEATABLE READ")
            yield c

    async def _lock(self, c: AsyncConnection, s: Session) -> int:
        # First statement takes the SQLite writer lock, including when the row exists.
        add = sqlite_insert if c.dialect.name == "sqlite" else pg_insert
        await c.execute(add(sessions).values(**_session(s), change_seq=0).on_conflict_do_nothing())
        return int(
            (
                await c.execute(
                    select(sessions.c.change_seq).filter_by(**_session(s)).with_for_update()
                )
            ).scalar_one()
        )

    async def _append(self, c: AsyncConnection, e: LiveEvent, seq: int) -> tuple[Outcome, int]:
        key = dict(**_source(e), event_id=e.event_id)
        row = (await c.execute(select(events).filter_by(**key))).first()
        prev = None
        if row:
            prev = LiveEvent.model_validate_json(row.data)
            if e.revision < prev.revision:
                return "stale", row.change_seq
            if e.revision == prev.revision:
                # Reception is local metadata; redelivery cannot change the stored timestamp.
                same = prev.model_copy(update={"received_at_utc": e.received_at_utc}) == e
                return ("duplicate" if same else "conflict"), row.change_seq
        seq += 1
        stmt = update(events).filter_by(**key) if row else insert(events).values(**key)
        await c.execute(
            stmt.values(
                start_ms=e.start_ms,
                end_ms=e.end_ms,
                op=e.op,
                data=e.model_dump_json(),
                change_seq=seq,
            )
        )
        change = Change(event=e, previous=prev, change_seq=seq)
        await c.execute(
            insert(log).values(**_session(e), change_seq=seq, data=change.model_dump_json())
        )
        await c.execute(
            update(sessions).filter_by(**_session(e)).values(change_seq=seq, summary_version=None)
        )
        await c.execute(delete(cache).filter_by(**_session(e)))
        return "applied", seq

    async def append(self, event: LiveEvent) -> tuple[Outcome, int]:
        async with self.engine.begin() as c:
            return await self._append(c, event, await self._lock(c, event))

    async def source_cursor(self, source: Source) -> str:
        async with self.engine.connect() as c:
            return await c.scalar(select(sources.c.after_id).filter_by(**_source(source))) or "0"

    async def append_page(
        self,
        target: Target,
        events: tuple[LiveEvent, ...],
        next_after_id: str,
        *,
        complete: bool = False,
    ) -> None:
        if not next_after_id.isascii() or not next_after_id.isdecimal():
            raise ValueError("invalid after_id")
        async with self.engine.begin() as c:
            seq = await self._lock(c, target)
            key = _source(target)
            row = (await c.execute(select(sources).filter_by(**key))).first()
            if (
                row
                and Target.model_validate_json(row.target).started_at_utc != target.started_at_utc
            ):
                raise ValueError("session origin changed")
            for item in events:
                if (
                    _source(item) != key
                    or item.start_ms < target.from_ms
                    or item.end_ms > target.to_ms
                ):
                    raise ValueError("page out of range")
                outcome, n = await self._append(c, item, seq)
                if outcome == "conflict":
                    raise ValueError("revision conflict")
                if outcome == "applied":
                    seq = n
            until = row.complete_until if row else 0
            if complete and target.from_ms <= until:
                until = max(until, target.to_ms)
            stmt = update(sources).filter_by(**key) if row else insert(sources).values(**key)
            await c.execute(
                stmt.values(
                    target=target.model_dump_json(),
                    after_id=str(max(int(next_after_id), int(row.after_id) if row else 0)),
                    complete_until=until,
                )
            )

    async def changes(
        self, consumer: str, session: Session, after: int, limit: int
    ) -> tuple[Change, ...]:
        if after < 0 or limit < 1:
            raise ValueError("invalid change range")
        async with self.engine.connect() as c:
            query = (
                select(log.c.data)
                .filter_by(**_session(session))
                .where(log.c.change_seq > after)
                .order_by(log.c.change_seq)
                .limit(limit)
            )
            return tuple(Change.model_validate_json(d) for d in await c.scalars(query))

    async def _offset(self, c: AsyncConnection, consumer: str, session: Session) -> int:
        if consumer == "index":
            consumer = self._index_consumer
        return int(
            await c.scalar(
                select(offsets.c.through).filter_by(**_session(session), consumer=consumer)
            )
            or 0
        )

    async def progress(self, consumer: str, session: Session) -> int:
        async with self.engine.connect() as c:
            return await self._offset(c, consumer, session)

    async def ack(
        self, consumer: str, session: Session, through: int, expected_version: int
    ) -> bool:
        """CAS on the previous consumer position. Through certifies the entire contiguous batch."""
        async with self.engine.begin() as c:
            seq = await self._lock(c, session)
            pos = await self._offset(c, consumer, session)
            if pos != expected_version or not pos < through <= seq:
                return False
            key = dict(
                **_session(session),
                consumer=self._index_consumer if consumer == "index" else consumer,
            )
            stmt = update(offsets).filter_by(**key) if pos else insert(offsets).values(**key)
            await c.execute(stmt.values(through=through))
            return True

    async def _version(self, c: AsyncConnection, s: Session) -> ScopeVersion:
        row = (await c.execute(select(sessions).filter_by(**_session(s)))).first()
        seq = row.change_seq if row else 0
        return ScopeVersion(
            **_session(s),
            change_seq=seq,
            content_version=seq,
            indexed_through=await self._offset(c, "index", s),
            index_version=self.index_version,
            summary_version=row.summary_version if row else None,
            sealed=False,
        )

    async def version(self, session: Session) -> ScopeVersion:
        async with self._read() as c:
            return await self._version(c, session)

    async def candidate_version(self, target: Target) -> ScopeVersion:
        """Certify coverage for this source in the same snapshot as the index offset."""
        async with self._read() as c:
            version = await self._version(c, target)
            if not self.index_version or target.ended_at_utc is None:
                return version
            row = (await c.execute(select(sources).filter_by(**_source(target)))).first()
            if row is None:
                return version
            observed = Target.model_validate_json(row.target)
            duration = (target.ended_at_utc - target.started_at_utc) // timedelta(milliseconds=1)
            sealed = (
                observed.started_at_utc == target.started_at_utc
                and observed.ended_at_utc == target.ended_at_utc
                and observed.from_ms == 0
                and observed.to_ms == duration
                and row.complete_until >= duration >= target.to_ms
            )
            return version.model_copy(update={"sealed": sealed})

    def _authorize(self, scope: AccessScope, target: Target) -> None:
        if scope.expires_at_utc <= self.clock() or not any(
            _source(t) == _source(target)
            and t.started_at_utc == target.started_at_utc
            and t.from_ms <= target.from_ms
            and target.to_ms <= t.to_ms
            for t in scope.ranges
        ):
            raise PermissionError("invalid scope")

    async def range(
        self, scope: AccessScope, interval: Target, cursor: str | None, limit: int
    ) -> EventPage:
        self._authorize(scope, interval)
        if limit < 1:
            raise ValueError("nonpositive limit")
        async with self._read() as c:
            version = await self._version(c, interval)
            key = _source(interval)
            origin = (await c.execute(select(sources).filter_by(**key))).first()
            if (
                origin
                and Target.model_validate_json(origin.target).started_at_utc
                != interval.started_at_utc
            ):
                raise PermissionError("session origin mismatch")
            stamp = sha256(
                (interval.model_dump_json() + scope.model_dump_json()).encode()
            ).hexdigest()
            q = (
                select(events.c.data)
                .filter_by(**key, op="upsert")
                .where(
                    events.c.start_ms < interval.to_ms,
                    events.c.end_ms > interval.from_ms,
                    or_(
                        *(
                            and_(events.c.start_ms >= g.from_ms, events.c.end_ms <= g.to_ms)
                            for g in scope.ranges
                            if _source(g) == key and g.started_at_utc == interval.started_at_utc
                        )
                    ),
                )
            )
            if cursor is not None:
                payload = json.loads(cursor)
                if not isinstance(payload, list) or len(payload) != 4:
                    raise ValueError("invalid cursor")
                signature, seq, start, event_id = payload
                if (
                    signature != stamp
                    or seq != version.change_seq
                    or type(start) is not int
                    or not isinstance(event_id, str)
                ):
                    raise ValueError("stale cursor")
                q = q.where(tuple_(events.c.start_ms, events.c.event_id) > (start, event_id))
            q = q.order_by(events.c.start_ms, events.c.event_id).limit(limit + 1)
            items = tuple(LiveEvent.model_validate_json(d) for d in await c.scalars(q))
            next_cursor = None
            if len(items) > limit:
                last = items[limit - 1]
                next_cursor = json.dumps([stamp, version.change_seq, last.start_ms, last.event_id])
            return EventPage(
                items=items[:limit],
                version=version,
                next_cursor=next_cursor,
                coverage=_coverage(interval, origin.complete_until if origin else 0),
            )

    async def _lookup(
        self, c: AsyncConnection, refs: tuple[EventRef, ...]
    ) -> dict[EventRef, LiveEvent]:
        found = {}
        for i in range(0, len(refs), 200):
            keys = [
                (r.room_id, r.live_session_id, r.source_type, r.event_id) for r in refs[i : i + 200]
            ]
            q = select(events.c.data).where(
                events.c.op == "upsert",
                tuple_(
                    events.c.room_id,
                    events.c.live_session_id,
                    events.c.source_type,
                    events.c.event_id,
                ).in_(keys),
            )
            for d in await c.scalars(q):
                e = LiveEvent.model_validate_json(d)
                found[_ref(e)] = e
        return found

    async def verify(self, scope: AccessScope, refs: tuple[EventRef, ...]) -> tuple[LiveEvent, ...]:
        if scope.expires_at_utc <= self.clock():
            raise PermissionError("expired scope")
        permitted = tuple(r for r in refs if any(_source(r) == _source(g) for g in scope.ranges))
        async with self._read() as c:
            found = await self._lookup(c, permitted)
            return tuple(
                e
                for r in permitted
                if (e := found.get(_ref(r))) and _allowed(scope, e, e.start_ms, e.end_ms)
            )

    async def neighbors(
        self, scope: AccessScope, target: Target, anchor: EventRef, limit: int
    ) -> tuple[LiveEvent, ...]:
        """At most limit preceding and limit following events, in chronological order."""
        self._authorize(scope, target)
        if limit < 1 or _source(anchor) != _source(target):
            raise ValueError("invalid neighbor request")
        async with self._read() as c:
            e = (await self._lookup(c, (anchor,))).get(_ref(anchor))
            if not e or not (target.from_ms <= e.start_ms and e.end_ms <= target.to_ms):
                return ()
            q = (
                select(events.c.data)
                .filter_by(**_source(target), op="upsert")
                .where(events.c.start_ms >= target.from_ms, events.c.end_ms <= target.to_ms)
            )
            order = tuple_(events.c.start_ms, events.c.event_id)
            pos = (e.start_ms, e.event_id)
            before = (
                await c.scalars(
                    q.where(order < pos)
                    .order_by(events.c.start_ms.desc(), events.c.event_id.desc())
                    .limit(limit)
                )
            ).all()
            after = (
                await c.scalars(
                    q.where(order > pos).order_by(events.c.start_ms, events.c.event_id).limit(limit)
                )
            ).all()
            return tuple(LiveEvent.model_validate_json(d) for d in [*reversed(before), *after])

    async def publish(self, snapshot: Window | Summary) -> None:
        t = snapshot.target
        async with self.engine.begin() as c:
            seq = await self._lock(c, t)
            if (
                snapshot.input_version != seq
                or snapshot.processed_through != seq
                or _source(snapshot.coverage) != _source(t)
            ):
                raise ValueError("stale snapshot")
            if isinstance(snapshot, Window) and (
                snapshot.analysis.window != t
                or snapshot.analysis.coverage != snapshot.coverage
                or snapshot.analysis.processed_through != seq
            ):
                raise ValueError("inconsistent window")
            refs = snapshot.evidence_refs
            found = await self._lookup(c, refs)
            for ref in refs:
                e = found.get(_ref(ref))
                if (
                    not e
                    or _source(e) != _source(t)
                    or e.start_ms < t.from_ms
                    or e.end_ms > t.to_ms
                ):
                    raise ValueError("invalid evidence")
            kind = "summary" if isinstance(snapshot, Summary) else "window"
            name = snapshot.summary_id if isinstance(snapshot, Summary) else ""
            key = sha256(
                json.dumps([kind, name, t.from_ms, t.to_ms, snapshot.granularity]).encode()
            ).hexdigest()
            args = dict(**_source(t), snapshot_key=key)
            data = snapshot.model_dump_json()
            if await c.scalar(select(cache.c.data).filter_by(**args)) == data:
                return
            await c.execute(delete(cache).filter_by(**args))
            await c.execute(insert(cache).values(**args, kind=kind, data=data))
            if isinstance(snapshot, Summary):
                prev = await c.scalar(select(sessions.c.summary_version).filter_by(**_session(t)))
                version = sha256(((prev or "") + data).encode()).hexdigest()
                await c.execute(
                    update(sessions).filter_by(**_session(t)).values(summary_version=version)
                )

    async def snapshots(
        self, scope: AccessScope, target: Target, version: ScopeVersion
    ) -> tuple[Window | Summary, ...]:
        self._authorize(scope, target)
        async with self._read() as c:
            if await self._version(c, target) != version:
                return ()
            result: list[Window | Summary] = []
            for row in await c.execute(
                select(cache).filter_by(**_source(target)).order_by(cache.c.snapshot_key)
            ):
                model = Window if row.kind == "window" else Summary
                item = model.model_validate_json(row.data)
                t = item.target
                if (
                    t.started_at_utc == target.started_at_utc
                    and target.from_ms <= t.from_ms
                    and t.to_ms <= target.to_ms
                ):
                    result.append(item)
            return tuple(result)
