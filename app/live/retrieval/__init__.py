"""Scoped live evidence. No legacy knowledge-base or chat tool fallback."""

import asyncio
import math
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import zip_longest

from pydantic import BaseModel, ConfigDict, Field

from app.core.time import utcnow
from app.live.contracts import (
    AccessScope,
    Budget,
    Count,
    Coverage,
    EventRef,
    EventStore,
    Evidence,
    EvidencePage,
    Index,
    Limits,
    LiveEvent,
    Mode,
    ScopeVersion,
    SearchSpec,
    Session,
    Source,
    Summary,
    Target,
    WarningCode,
)
from app.providers.base import RerankProvider
from app.retrieval.tokenizer import tokenize

_MS = timedelta(milliseconds=1)


def _session(item: Session) -> Session:
    return Session(room_id=item.room_id, live_session_id=item.live_session_id)


def _source(item: Source) -> tuple[str, str, str]:
    return item.room_id, item.live_session_id, item.source_type


def _ref(event: LiveEvent) -> EventRef:
    return EventRef(**event.model_dump(include=set(EventRef.model_fields)))


def _grants(scope: AccessScope, target: Target) -> tuple[Target, ...]:
    return tuple(
        g
        for g in scope.ranges
        if _source(g) == _source(target)
        and g.started_at_utc == target.started_at_utc
        and g.from_ms <= target.from_ms
        and target.to_ms <= g.to_ms
    )


def _eligible(e: LiveEvent, target: Target, scope: AccessScope) -> bool:
    return (
        e.op == "upsert"
        and _source(e) == _source(target)
        and e.start_ms < target.to_ms
        and target.from_ms < e.end_ms
        and any(
            g.from_ms <= e.start_ms and e.end_ms <= g.to_ms
            for g in scope.ranges
            if _source(g) == _source(target) and g.started_at_utc == target.started_at_utc
        )
    )


def _evidence(e: LiveEvent) -> Evidence:
    ref = _ref(e)
    return Evidence(
        **ref.model_dump(),
        start_ms=e.start_ms,
        end_ms=e.end_ms,
        evidence_id=sha256(ref.model_dump_json().encode()).hexdigest(),
        text=e.text or "",
        granularity="event",
        retrieval_channels=("sql",),
    )


def _interleave(groups: Sequence[Sequence[Evidence]]) -> list[Evidence]:
    return [item for row in zip_longest(*groups) for item in row if item is not None]


class _Cursor(BaseModel):
    model_config = ConfigDict(extra="forbid")
    signature: str
    offset: Count = 0
    positions: list[tuple[str | None, Count]] = Field(default_factory=list)


def _failed(warning: WarningCode) -> EvidencePage:
    return EvidencePage(
        items=(), coverage=(), status="unavailable", warnings=(warning,), versions=()
    )


class LiveRetrieval:
    def __init__(
        self,
        store: EventStore,
        index: Index | None = None,
        reranker: RerankProvider | None = None,
        *,
        clock: Callable[[], datetime] = utcnow,
    ):
        self.store = store
        self.index = index
        self.reranker = reranker
        self.clock = clock

    async def search(self, scope: AccessScope, spec: SearchSpec, budget: Budget) -> EvidencePage:
        if scope.expires_at_utc <= self.clock() or not all(_grants(scope, t) for t in spec.targets):
            raise PermissionError("unauthorized retrieval")
        if spec.operation == "associate":
            if len({_session(t) for t in spec.targets}) != 1 or max(
                t.from_ms for t in spec.targets
            ) >= min(t.to_ms for t in spec.targets):
                raise ValueError("association requires a shared session and window")
        if spec.operation == "neighbors" and (
            len(spec.targets) != 1
            or not spec.anchor_event
            or _source(spec.targets[0]) != _source(spec.anchor_event)
        ):
            raise PermissionError("anchor outside target")
        if spec.cursor and spec.operation in ("keyword", "dense", "hybrid"):
            raise ValueError("ranked retrieval has no cursor")
        ticket = await budget.reserve("tool")
        if ticket is None:
            return _failed("budget_exhausted")
        try:
            async with asyncio.timeout(budget.remaining_seconds()):
                result = await self._search(scope, spec, budget)
                if scope.expires_at_utc <= self.clock():
                    raise PermissionError("expired scope")
                return result
        except (PermissionError, ValueError):
            raise
        except TimeoutError:
            return _failed("timeout")
        except Exception:
            # A failed SQL verification must never expose unverified index payloads.
            return _failed("unavailable")
        finally:
            await budget.settle(ticket)

    async def _search(self, scope: AccessScope, spec: SearchSpec, budget: Budget) -> EvidencePage:
        versions = {
            session: await self.store.version(session)
            for session in dict.fromkeys(map(_session, spec.targets))
        }
        key = (
            scope.model_dump_json()
            + spec.model_dump_json(exclude={"cursor"})
            + "".join(
                v.model_dump_json(
                    include={"room_id", "live_session_id", "content_version", "summary_version"}
                    if spec.operation == "summary"
                    else {"room_id", "live_session_id", "content_version"}
                )
                for v in versions.values()
            )
        )
        signature = sha256(key.encode()).hexdigest()
        pos = (
            _Cursor.model_validate_json(spec.cursor)
            if spec.cursor is not None
            else _Cursor(signature=signature, positions=[(None, 0)] * len(spec.targets))
        )
        if pos.signature != signature or len(pos.positions) != len(spec.targets):
            raise ValueError("stale or mismatched retrieval cursor")
        coverage: list[Coverage] = []
        warnings: list[WarningCode] = []
        more = False
        if spec.operation in ("range", "associate"):
            items, more = await self._timeline(scope, spec, pos, coverage)
        elif spec.operation == "neighbors":
            items, more = await self._neighbors(scope, spec, pos, coverage)
        elif spec.operation == "summary":
            items = await self._summaries(scope, spec, versions, coverage, warnings)
            if not items:
                return _failed("insufficient_evidence")
            items = items[pos.offset :]
            more = len(items) > spec.page_size
            items = items[: spec.page_size]
            pos.offset += len(items)
        else:
            items = await self._ranked(scope, spec, versions, budget, coverage, warnings)
        for session, version in versions.items():
            latest = await self.store.version(session)
            if latest.content_version != version.content_version or (
                spec.operation == "summary" and latest.summary_version != version.summary_version
            ):
                return _failed("stale_evidence")
        if not items and "unavailable" in warnings:
            return _failed("unavailable")
        if any(c.missing for c in coverage):
            warnings.append("partial_coverage")
        return EvidencePage(
            items=tuple(items),
            coverage=tuple(coverage),
            versions=tuple(versions.values()),
            next_cursor=pos.model_dump_json() if more else None,
            warnings=tuple(dict.fromkeys(warnings)),
            status="partial" if warnings else "ok" if items else "empty",
        )

    async def _timeline(
        self, scope: AccessScope, spec: SearchSpec, pos: _Cursor, coverage: list[Coverage]
    ) -> tuple[list[Evidence], bool]:
        # Each SQL cursor points to the beginning of a page. Keep the number already
        # emitted from that page so another source cannot push events past a cursor.
        ordered = []
        lookahead = []
        for i, target in enumerate(spec.targets):
            cursor, skip = pos.positions[i]
            page = await self.store.range(scope, target, cursor, spec.page_size)
            coverage.append(page.coverage)
            if skip > len(page.items):
                raise ValueError("invalid page position")
            for e in page.items[skip:]:
                if not _eligible(e, target, scope):
                    raise PermissionError("event outside scope")
                ordered.append(
                    (target.started_at_utc + e.start_ms * _MS, _source(e), e.event_id, i, e)
                )
            lookahead.append(page)
        items: dict[EventRef, Evidence] = {}
        exhausted = False
        for _, _, _, i, e in sorted(ordered):
            # Advance all streams tied on the same event before returning a
            # cursor, even if this event ended one of their SQL pages.
            if (exhausted or len(items) == spec.page_size) and _ref(e) not in items:
                break
            items[_ref(e)] = _evidence(e)
            cursor, skip = pos.positions[i]
            page = lookahead[i]
            if skip + 1 == len(page.items) and page.next_cursor:
                pos.positions[i] = (page.next_cursor, 0)
                exhausted = True
            else:
                pos.positions[i] = (cursor, skip + 1)
        more = exhausted or any(
            skip < len(page.items) for (_, skip), page in zip(pos.positions, lookahead, strict=True)
        )
        return list(items.values()), more

    async def _neighbors(
        self, scope: AccessScope, spec: SearchSpec, pos: _Cursor, coverage: list[Coverage]
    ) -> tuple[list[Evidence], bool]:
        t = spec.targets[0]
        anchor = spec.anchor_event
        assert anchor
        found = await self.store.verify(scope, (anchor,))
        if not found or not (t.from_ms <= found[0].start_ms and found[0].end_ms <= t.to_ms):
            raise PermissionError("invalid or unavailable anchor")
        page = await self.store.range(scope, t, None, 1)
        coverage.append(page.coverage)
        if pos.offset > page.version.change_seq:
            raise ValueError("invalid neighbor offset")
        # T05 exposes a bounded same-source neighbor query beyond the common port.
        read = getattr(self.store, "neighbors", None)
        if read is None:
            raise NotImplementedError("neighbor lookup unavailable")
        rows = await read(scope, t, anchor, pos.offset + spec.page_size + 1)
        before: list[Evidence] = []
        after: list[Evidence] = []
        for e in rows:
            if not _eligible(e, t, scope):
                raise PermissionError("neighbor outside scope")
            group = (
                before if (e.start_ms, e.event_id) < (found[0].start_ms, anchor.event_id) else after
            )
            group.append(_evidence(e))
        neighbors = _interleave([before[::-1], after])[pos.offset :]
        pos.offset += min(len(neighbors), spec.page_size)
        return sorted(neighbors[: spec.page_size], key=lambda x: (x.start_ms, x.event_id)), len(
            neighbors
        ) > spec.page_size

    async def _summaries(
        self,
        scope: AccessScope,
        spec: SearchSpec,
        versions: dict[Session, ScopeVersion],
        coverage: list[Coverage],
        warnings: list[WarningCode],
    ) -> list[Evidence]:
        items: list[Evidence] = []
        for t in spec.targets:
            version = versions[_session(t)]
            snapshots = await self.store.snapshots(scope, t, version)
            count = len(items)
            for s in snapshots:
                if not isinstance(s, Summary) or spec.granularity not in ("event", s.granularity):
                    continue
                if (
                    not s.evidence_refs
                    or s.input_version != version.content_version
                    or s.processed_through != version.change_seq
                    or not _grants(scope, s.target)
                    or _source(s.target) != _source(t)
                    or s.target.from_ms < t.from_ms
                    or s.target.to_ms > t.to_ms
                ):
                    warnings.append("stale_evidence")
                    continue
                rows = await self.store.verify(scope, s.evidence_refs)
                if tuple(map(_ref, rows)) != s.evidence_refs or not all(
                    _eligible(e, s.target, scope) for e in rows
                ):
                    warnings.append("stale_evidence")
                    continue
                coverage.append(s.coverage)
                # Each summary retains its verified source references as separate citations.
                for e in rows:
                    source = _evidence(e)
                    items.append(
                        source.model_copy(
                            update=dict(
                                text=s.text,
                                granularity=s.granularity,
                                topic_id=s.summary_id,
                                evidence_id=sha256(
                                    (
                                        source.evidence_id + s.summary_id + s.computation_version
                                    ).encode()
                                ).hexdigest(),
                                retrieval_channels=("summary",),
                            )
                        )
                    )
            if count == len(items):
                warnings.append("partial_coverage")
        return items

    async def _cold(
        self,
        scope: AccessScope,
        t: Target,
        query: str,
        mode: Mode,
        limits: Limits,
        warnings: list[WarningCode],
    ) -> tuple[list[Evidence], bool]:
        if self.index is None:
            warnings.append("unavailable")
            return [], True
        try:
            result = await self.index.search(scope, (t,), query, mode, limits)
        except PermissionError:
            raise
        except Exception:
            warnings.append("unavailable")
            return [], True
        warnings.extend(result.warnings)
        if result.status == "unavailable":
            warnings.append("unavailable")
            return [], True
        if result.status == "partial":
            warnings.append("degraded")
        refs = tuple(
            dict.fromkeys(
                r for hit in result.items for r in hit.chunk.events if _source(r) == _source(t)
            )
        )
        verified = (
            {_ref(e): e for e in await self.store.verify(scope, refs) if _eligible(e, t, scope)}
            if refs
            else {}
        )
        candidates: dict[EventRef, Evidence] = {}
        stale = False
        for hit in result.items:
            chunk = hit.chunk
            if _source(chunk) != _source(t) or not any(
                g.from_ms <= chunk.start_ms and chunk.end_ms <= g.to_ms for g in _grants(scope, t)
            ):
                stale = True
                continue
            for ref in chunk.events:
                row = verified.get(ref)
                if not row or not chunk.start_ms <= row.start_ms < row.end_ms <= chunk.end_ms:
                    stale = True
                    continue
                if ref not in candidates:
                    candidates[ref] = _evidence(row).model_copy(
                        update=dict(
                            score=hit.score,
                            chunk_id=chunk.chunk_id,
                            topic_id=chunk.topic_id,
                            retrieval_channels=result.channels,
                        )
                    )
        if stale:
            warnings.append("stale_evidence")
        return list(candidates.values()), stale or result.status == "partial"

    async def _hot(
        self,
        scope: AccessScope,
        t: Target,
        query: str,
        limit: int,
        scan_all: bool,
        coverage: list[Coverage],
    ) -> list[Evidence]:
        # The consumer change log is not scoped. When indexing lags, scan only
        # authorized SQL pages, including late additions in historical windows.
        recent = (self.clock() - t.started_at_utc) // _MS - 300_000
        start = t.from_ms if scan_all else max(t.from_ms, recent)
        page = await self.store.range(scope, t, None, 100)
        coverage.append(page.coverage)
        if start >= t.to_ms:
            return []
        if start > t.from_ms:
            t = t.model_copy(update={"from_ms": start})
            page = await self.store.range(scope, t, None, 100)
        tokens = set(tokenize(query))
        best: list[tuple[int, LiveEvent]] = []
        while True:
            for e in page.items:
                if not _eligible(e, t, scope):
                    raise PermissionError("event outside scope")
                if e.text:
                    score = len(tokens.intersection(tokenize(e.text))) + int(
                        query.casefold() in e.text.casefold()
                    )
                    if score:
                        best.append((score, e))
            best.sort(key=lambda x: x[0], reverse=True)
            del best[limit:]
            if not page.next_cursor:
                break
            page = await self.store.range(scope, t, page.next_cursor, 100)
        return [_evidence(row) for _, row in best]

    async def _ranked(
        self,
        scope: AccessScope,
        spec: SearchSpec,
        versions: dict[Session, ScopeVersion],
        budget: Budget,
        coverage: list[Coverage],
        warnings: list[WarningCode],
    ) -> list[Evidence]:
        limits = spec.limits
        query = spec.query
        mode = spec.operation
        assert limits and query and mode in ("keyword", "dense", "hybrid")
        groups: dict[Session, list[list[Evidence]]] = {}
        for t in spec.targets:
            session = _session(t)
            version = versions[session]
            cold, fallback = await self._cold(scope, t, query, mode, limits, warnings)
            lag = version.indexed_through < version.change_seq
            if lag and mode != "keyword":
                warnings.append("partial_coverage")
            hot = await self._hot(scope, t, query, limits.fusion_k, lag or fallback, coverage)
            groups.setdefault(session, []).extend([cold, hot])
        # Qdrant already fused its channels. Interleave independent sources
        # without comparing lexical and RRF scores or fusing a second time.
        unique: dict[str, Evidence] = {}
        for candidate in _interleave([_interleave(rows) for rows in groups.values()]):
            old = unique.get(candidate.evidence_id)
            if old is None:
                unique[candidate.evidence_id] = candidate
            else:
                channels = tuple(
                    dict.fromkeys(old.retrieval_channels + candidate.retrieval_channels)
                )
                unique[candidate.evidence_id] = (old if old.chunk_id else candidate).model_copy(
                    update={"retrieval_channels": channels}
                )
        pool = list(unique.values())[: limits.fusion_k]
        if not pool:
            return []
        if scope.expires_at_utc <= self.clock():
            raise PermissionError("expired scope")
        ranked = await self._rerank(query, pool, budget, warnings)
        # Give each session with candidates a slot before filling remaining N.
        first: dict[Session, Evidence] = {}
        for item in ranked:
            first.setdefault(_session(item), item)
        if len(first) > limits.rerank_n or len(first) < len(groups):
            warnings.append("partial_coverage")
        selected = list(first.values())[: limits.rerank_n]
        for item in ranked:
            if len(selected) == limits.rerank_n:
                break
            if item not in selected:
                selected.append(item)
        return [item.model_copy(update={"rank": rank}) for rank, item in enumerate(selected, 1)]

    async def _rerank(
        self, query: str, pool: list[Evidence], budget: Budget, warnings: list[WarningCode]
    ) -> list[Evidence]:
        if not self.reranker:
            warnings.append("degraded")
            return pool
        docs = [item.text for item in pool]
        estimate = sum(len((query + text).encode()) for text in docs)
        ticket = await budget.reserve("model", estimate)
        if ticket is None:
            warnings.append("budget_exhausted")
            return pool
        try:
            pairs = await self.reranker.rerank(query, docs, top_n=len(pool))
            if (
                getattr(self.reranker, "backend", None) == "lexical"
                or sorted(i for i, _ in pairs) != list(range(len(pool)))
                or not all(math.isfinite(score) for _, score in pairs)
            ):
                raise ValueError("rerank unavailable")
            return [pool[i].model_copy(update={"score": score}) for i, score in pairs]
        except Exception:
            warnings.append("degraded")
            return pool
        finally:
            await budget.settle(ticket)
