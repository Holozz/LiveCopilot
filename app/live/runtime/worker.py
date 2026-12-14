"""Opt-in worker for assigned StreamHub rooms and sessions."""

import asyncio
import logging
import sqlite3
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

import aiosqlite
import httpx
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from app.config.settings import LiveWorkerRoom, LiveWorkerSession, Settings
from app.core.time import utcnow
from app.live.analysis import WindowConsumer
from app.live.contracts import AccessScope, Target
from app.live.indexing import IndexConsumer
from app.live.ingress import ClosingPass, StreamHubReplay
from app.live.storage import SqlEventStore
from app.live.summaries import SummaryBuilder

from .streamhub import StreamHub

logger = logging.getLogger(__name__)
_DEADLINE = 15
_MS = timedelta(milliseconds=1)


class LiveWorker:
    def __init__(
        self,
        settings: Settings,
        store: SqlEventStore,
        hub: StreamHub,
        client: httpx.AsyncClient,
        index: IndexConsumer | None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.hub = hub
        self.index = index
        self.assignments = settings.live_worker_sessions
        self.rooms = settings.live_worker_rooms
        if not (self.assignments or self.rooms) or len(
            {(s.room_id, s.live_session_id) for s in self.assignments}
        ) != len(self.assignments):
            raise ValueError("expected unique worker session assignments")
        if len({room.room_id for room in self.rooms}) != len(self.rooms):
            raise ValueError("expected unique worker room assignments")
        token = settings.streamhub_copilot_sync_token
        self.replay = None
        if token.get_secret_value().strip():
            if token == settings.streamhub_copilot_token:
                raise ValueError("scope and sync credentials must be distinct")
            self.replay = StreamHubReplay(client, settings.streamhub_live_url, token)
        self.summaries = SummaryBuilder(store) if settings.live_summaries_enabled else None
        if not (self.replay or self.index or settings.live_analysis_enabled or self.summaries):
            raise ValueError("no background operation configured")
        self._closed: set[tuple[str, str]] = set()
        self._closed_attempt: dict[tuple[str, str], float] = {}
        self._closing: dict[tuple[str, str], ClosingPass] = {}
        self._windows: dict[tuple[str, str], tuple[int, int, int]] = {}
        self._lock_db = None
        self._lock_engine = None
        url = store.engine.url
        if (
            url.get_backend_name() == "sqlite"
            and url.database
            and url.database != ":memory:"
            and not url.query
        ):
            path = Path(url.database).resolve()
            self._lock_db = path.with_name(path.name + ".live-worker")
        elif url.get_backend_name() == "postgresql":
            self._lock_engine = create_async_engine(url, poolclass=NullPool)
        else:
            raise ValueError("worker requires a file-backed SQLite or PostgreSQL database")

    @asynccontextmanager
    async def _lock(self) -> AsyncIterator[bool]:
        # One transaction per bounded polling pass. Keep the lock connection
        # independent so work can still use a single-connection application pool.
        if self._lock_db is not None:
            async with aiosqlite.connect(self._lock_db, timeout=0) as conn:
                try:
                    await conn.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError as exc:
                    if exc.sqlite_errorcode not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                        raise
                    yield False
                else:
                    yield True
        else:
            assert self._lock_engine is not None
            async with self._lock_engine.begin() as conn:
                locked = await conn.scalar(text("SELECT pg_try_advisory_xact_lock(1279874627, 14)"))
                yield bool(locked)

    async def _scope(
        self, assignment: LiveWorkerSession | LiveWorkerRoom
    ) -> tuple[AccessScope, Target] | None:
        now = utcnow()
        session_id = (
            assignment.live_session_id if isinstance(assignment, LiveWorkerSession) else None
        )
        scope = await self.hub.fetch_scope(
            {
                "principal_id": assignment.principal_id,
                "room_id": assignment.room_id,
                "live_session_ids": [session_id] if session_id else [],
                "source_types": ["danmaku"],
                "as_of": now.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            }
        )
        if scope.principal_id != assignment.principal_id or scope.expires_at_utc <= utcnow():
            raise PermissionError("invalid worker authorization")
        for grant in sorted(
            scope.ranges,
            key=lambda target: (target.started_at_utc, int(target.live_session_id)),
            reverse=True,
        ):
            if (grant.room_id, grant.source_type, grant.from_ms) == (
                assignment.room_id,
                "danmaku",
                0,
            ) and (session_id is None or session_id == grant.live_session_id):
                end = min(grant.to_ms, (now - grant.started_at_utc) // _MS)
                if end > 0:
                    return scope, grant.model_copy(update={"to_ms": end})
        if session_id is not None:
            raise PermissionError("no full danmaku grant for assigned session")
        return None

    async def _analysis(self, scope: AccessScope, target: Target) -> None:
        progress = await self.store.progress("analysis", target)
        version = await self.store.version(target)
        key = (target.room_id, target.live_session_id)
        previous = self._windows.get(key)
        if progress == version.change_seq and previous and previous[0] == progress:
            _, end, count = previous
            if target.ended_at_utc is not None or count == 0 or target.to_ms - end < 15_000:
                return
        consumer = WindowConsumer(self.store, scope, target)
        batch = await self.store.changes("analysis", target, progress, 256)
        through = await consumer.process(batch, version, progress)
        if through > progress and not await self.store.ack("analysis", target, through, progress):
            raise RuntimeError("analysis progress changed")
        assert consumer.last_stats is not None
        self._windows[key] = (through, target.to_ms, consumer.last_stats.count)

    async def _index(self, target: Target) -> int | None:
        assert self.index is not None
        version = await self.store.version(target)
        progress = version.indexed_through
        if progress == version.change_seq:
            return None
        batch = await self.store.changes("index", target, progress, self.index.batch_size)
        if not batch:
            raise ValueError("missing pending index batch")
        if any(
            item.source_type != target.source_type
            or not target.from_ms <= item.start_ms < item.end_ms <= target.to_ms
            for change in batch
            for item in (change.event, change.previous)
            if item is not None
        ):
            raise PermissionError("index batch includes events beyond trusted worker scope")
        through = await self.index.process(batch, version, progress)
        return version.change_seq - through if through > progress else None

    async def _stage(
        self, name: str, run: Callable[[], Awaitable[object]], timeout: float
    ) -> object:
        try:
            if timeout <= 0:
                raise PermissionError("worker scope expired")
            async with asyncio.timeout(timeout):
                outcome = await run()
            logger.info("live_worker_stage name=%s outcome=%s", name, outcome)
            return outcome
        except Exception as exc:
            logger.warning("live_worker_stage_failed name=%s error=%s", name, type(exc).__name__)
            return None

    async def _consume(
        self, assignment: LiveWorkerSession | LiveWorkerRoom, visited: set[tuple[str, str]]
    ) -> bool:
        try:
            async with asyncio.timeout(_DEADLINE):
                resolved = await self._scope(assignment)
        except Exception as exc:
            logger.warning("live_worker_scope_unavailable error=%s", type(exc).__name__)
            return False
        if resolved is None:
            return False
        scope, target = resolved
        key = (target.room_id, target.live_session_id)
        if key in visited:
            return False
        visited.add(key)
        replay = self.replay
        closed = target.ended_at_utc is not None
        closing = self._closing.get(key)
        if closing is not None and closing.target != target:
            self._closing.pop(key)
            self._closed_attempt.pop(key, None)
            closing = None
        now = time.monotonic()
        if (
            replay
            and key not in self._closed
            and (
                not closed
                or key not in self._closed_attempt
                or now - self._closed_attempt[key] >= 60
            )
        ):
            if closed:
                self._closed_attempt[key] = now
                closing = self._closing.setdefault(key, ClosingPass(target))
            coverage = await self._stage(
                "sync",
                lambda: replay.sync(self.store, target, closing=closing),
                min(_DEADLINE, (scope.expires_at_utc - utcnow()).total_seconds()),
            )
            if coverage == "complete" and closed:
                self._closed.add(key)
                self._closing.pop(key, None)
        remaining = None
        if self.index:
            remaining = await self._stage(
                "index",
                lambda: self._index(target),
                min(_DEADLINE, (scope.expires_at_utc - utcnow()).total_seconds()),
            )
        if self.settings.live_analysis_enabled:
            await self._stage(
                "analysis",
                lambda: self._analysis(scope, target),
                min(_DEADLINE, (scope.expires_at_utc - utcnow()).total_seconds()),
            )
        summaries = self.summaries
        if summaries is not None and closed:

            async def refresh_summaries() -> int:
                return len(await summaries.refresh(scope, target))

            await self._stage(
                "summary",
                refresh_summaries,
                min(_DEADLINE, (scope.expires_at_utc - utcnow()).total_seconds()),
            )

        # Zero remaining still means a batch was committed. Overlap-only syncs
        # do not advance the index and must not keep polling at the fast rate.
        return remaining is not None and (not closed or bool(remaining))

    async def run_once(self) -> bool:
        active = False
        async with self._lock() as acquired:
            if acquired:
                visited: set[tuple[str, str]] = set()
                assignments: tuple[LiveWorkerSession | LiveWorkerRoom, ...] = (
                    *self.assignments,
                    *self.rooms,
                )
                for assignment in assignments:
                    if await self._consume(assignment, visited):
                        active = True
        return active

    async def run(self) -> None:
        try:
            while True:
                delay = self.settings.live_poll_seconds
                try:
                    active = await self.run_once()
                    if active and self.settings.live_active_poll_seconds is not None:
                        delay = min(delay, self.settings.live_active_poll_seconds)
                except Exception as exc:
                    logger.warning("live_worker_pass_failed error=%s", type(exc).__name__)
                await asyncio.sleep(delay)
        finally:
            if self._lock_engine:
                await self._lock_engine.dispose()
