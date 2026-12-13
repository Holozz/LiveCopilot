"""Projection inputs. Use the sync service's session target, never a user's chat window."""

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import httpx
from anyio import open_file
from pydantic import Field, SecretStr, StrictBool

from app.core.time import utcnow
from app.live.contracts import EventStore, Id, LiveEvent, Session, Target, Text, Utc
from app.live.contracts.core import Contract

if TYPE_CHECKING:
    from app.live.storage import SqlEventStore

_MS = timedelta(milliseconds=1)


class _Message(Session):
    message_id: Id
    created_at_utc: Utc
    text: Text


class _Page(Contract):
    items: tuple[_Message, ...]
    next_after_id: str = Field(pattern=r"^(0|[1-9][0-9]*)$")
    has_more: StrictBool
    coverage: Literal["partial", "complete"]


def _validate_target(event: LiveEvent, target: Target) -> None:
    if (
        event.room_id != target.room_id
        or event.live_session_id != target.live_session_id
        or event.source_type != target.source_type
        or event.start_ms < target.from_ms
        or event.end_ms > target.to_ms
    ):
        raise ValueError("event outside replay target")


def _events(
    page: _Page, target: Target, after: int, limit: int
) -> tuple[tuple[LiveEvent, ...], bool]:
    if len(page.items) > limit or (not page.items and page.has_more):
        raise ValueError("invalid message page")
    now = utcnow()
    received = now.replace(microsecond=now.microsecond // 1000 * 1000)
    events = []
    deferred = False
    for msg in page.items:
        if int(msg.message_id) <= after:
            raise ValueError("non-increasing message id")
        after = int(msg.message_id)
        start = (msg.created_at_utc - target.started_at_utc) // _MS
        event = LiveEvent(
            room_id=msg.room_id,
            live_session_id=msg.live_session_id,
            source_type="danmaku",
            event_id=msg.message_id,
            revision=1,
            op="upsert",
            text=msg.text,
            start_ms=start,
            end_ms=start + 1,
            received_at_utc=received,
        )
        if target.ended_at_utc is None and event.end_ms > target.to_ms:
            if (event.room_id, event.live_session_id) != (target.room_id, target.live_session_id):
                raise ValueError("event outside replay target")
            deferred = True
        else:
            _validate_target(event, target)
        if not deferred:
            events.append(event)
    if int(page.next_after_id) != after:
        raise ValueError("cursor does not match the last message id")
    return tuple(events), deferred


@dataclass
class ClosingPass:
    """Progress within one full scan. Restarting the worker safely restarts the scan."""

    target: Target
    after: int = 0
    complete: bool = True


class StreamHubReplay:
    """Supply an internal service origin and a dedicated sync credential. Caller owns the client."""

    def __init__(self, client: httpx.AsyncClient, base_url: str, sync_token: SecretStr):
        url = httpx.URL(base_url)
        if (
            url.scheme not in ("http", "https")
            or not url.host
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise ValueError("invalid StreamHub origin")
        if not sync_token.get_secret_value().strip():
            raise PermissionError("sync credential required")
        self._client = client
        self._url = base_url.rstrip("/")
        self._token = sync_token

    async def _read(self, target: Target, after: int, limit: int) -> _Page:
        response = await self._client.get(
            f"{self._url}/internal/copilot/v1/sessions/{target.live_session_id}/messages",
            params={"roomId": target.room_id, "afterId": str(after), "limit": limit},
            headers={"Authorization": f"Bearer {self._token.get_secret_value()}"},
            follow_redirects=False,
        )
        if response.status_code in (401, 403):
            raise PermissionError("sync service denied")
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict):
            raise ValueError("invalid sync envelope")
        if body.get("success") is not True:
            if body.get("code") in ("FORBIDDEN", "UNAUTHORIZED", "COMMON-401", "COMMON-403"):
                raise PermissionError("sync service denied")
            raise OSError("sync service unavailable")
        return _Page.model_validate(body.get("data"))

    async def sync(
        self,
        store: "SqlEventStore",
        target: Target,
        *,
        limit: int = 100,
        overlap_ids: int = 100,
        closing: ClosingPass | None = None,
    ) -> Literal["partial", "complete"]:
        """Replay overlapping IDs while live. Reconcile a closed session from the start.

        An ID gap proves nothing about coverage. While live, stop at the first
        message beyond the authorized time cutoff so the next pass can retry it.
        """
        if (
            target.source_type != "danmaku"
            or target.from_ms
            or not 1 <= limit <= 100
            or overlap_ids < 1
        ):
            raise ValueError("expected a full danmaku target and valid pagination")
        closed = target.ended_at_utc is not None
        if (
            target.ended_at_utc
            and target.to_ms != (target.ended_at_utc - target.started_at_utc) // _MS
        ):
            raise ValueError("incomplete closed session target")
        if closing is not None and (not closed or closing.target != target):
            raise ValueError("closing cursor does not match session bounds")
        if closed:
            closing = closing or ClosingPass(target)
            after, complete = closing.after, closing.complete
        else:
            after = max(0, int(await store.source_cursor(target)) - overlap_ids)
            complete = False
        while True:
            page = await self._read(target, after, limit)
            events, deferred = _events(page, target, after, limit)
            if deferred:
                if events:
                    await store.append_page(target, events, events[-1].event_id)
                return "partial"
            complete = complete and page.coverage == "complete"
            await store.append_page(
                target, events, page.next_after_id, complete=complete and not page.has_more
            )
            if not page.has_more:
                if closing is not None:
                    closing.after, closing.complete = 0, True
                return "complete" if complete else "partial"
            after = int(page.next_after_id)
            if closing is not None:
                closing.after, closing.complete = after, complete


class _Record(Contract):
    origin: Literal["replay"]
    event: LiveEvent


async def replay_file(store: EventStore, target: Target, path: Path) -> int:
    """Read UTF-8 JSONL records {"origin":"replay","event":<LiveEvent>} into an offline store.

    Lines commit independently. Replay from the beginning after a failure. No StreamHub
    cursor or completeness flag is written for synthetic data.
    """
    applied = 0
    async with await open_file(path, encoding="utf-8") as stream:
        async for line in stream:
            event = _Record.model_validate_json(line).event
            _validate_target(event, target)
            status, _ = await store.append(event)
            if status == "conflict":
                raise ValueError("conflicting replay revision")
            applied += int(status == "applied")
    return applied
