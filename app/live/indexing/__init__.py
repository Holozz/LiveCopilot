"""Bounded indexing of a single committed session log.

T14 schedules one active writer per session. After failure call run_once again:
the durable offset advances only after all replacements and removals succeed.
Keep chunk rules and embedding model fixed for the life of the collection.
"""

import math
from collections.abc import Iterable

import httpx

from app.core.retry import is_retryable_status, with_exponential_backoff
from app.live.contracts import (
    Change,
    ChunkRef,
    EventRef,
    EventStore,
    Index,
    LiveChunk,
    LiveEvent,
    ScopeVersion,
    Session,
)
from app.providers.base import EmbeddingProvider
from app.providers.embeddings import (
    BgeM3EmbeddingProvider,
    HashEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
)

_CHARS = 384


def chunks_for(event: LiveEvent) -> tuple[LiveChunk, ...]:
    """Do not estimate word timing. Each slice retains its original event interval."""
    if event.op == "delete" or not event.text:
        return ()
    source = event.model_dump(include={"room_id", "live_session_id", "source_type"})
    ref = EventRef(**source, event_id=event.event_id, revision=event.revision)
    return tuple(
        LiveChunk(
            **source,
            chunk_id=f"{event.event_id}:{offset // _CHARS}",
            chunk_revision=event.revision,
            text=piece,
            start_ms=event.start_ms,
            end_ms=event.end_ms,
            events=(ref,),
            rule_version="event-384-v1",
        )
        for offset in range(0, len(event.text), _CHARS)
        if (piece := event.text[offset : offset + _CHARS].strip())
    )


def _previous(changes: Iterable[Change]) -> Iterable[ChunkRef]:
    for change in changes:
        if change.previous:
            for chunk in chunks_for(change.previous):
                yield ChunkRef(**chunk.model_dump(include=set(ChunkRef.model_fields)))


class IndexConsumer:
    def __init__(
        self,
        store: EventStore,
        index: Index,
        embedding: EmbeddingProvider,
        *,
        model: str,
        index_version: str,
        batch_size: int = 32,
        retries: int = 1,
    ) -> None:
        if not model.strip() or not index_version.strip() or batch_size <= 0 or retries < 0:
            raise ValueError("invalid index configuration")
        self.store = store
        self.index = index
        self.embedding = embedding
        self.model = model
        self.index_version = index_version
        self.batch_size = batch_size
        self.retries = retries
        self.dim = embedding.dim
        self._check_provider()

    def _check_provider(self) -> None:
        # The shared embedding protocol does not expose model identity. Check
        # the actual configured names on both built-in production providers.
        provider = self.embedding
        if isinstance(provider, BgeM3EmbeddingProvider):
            name = provider._settings.local_embedding_model
        elif isinstance(provider, OpenAICompatibleEmbeddingProvider):
            name = provider._settings.embedding_model
        else:
            name = getattr(provider, "model", self.model)
        if (
            isinstance(provider, HashEmbeddingProvider)
            or getattr(provider, "backend", None) == "hash"
            or name != self.model
            or self.dim <= 0
            or provider.dim != self.dim
        ):
            raise ValueError("incompatible indexing embedding")
        if (
            getattr(self.index, "embedding", provider) is not provider
            or getattr(self.index, "dim", self.dim) != self.dim
            or getattr(self.index, "version", self.index_version) != self.index_version
            or getattr(self.index, "metadata", {}).get("model", self.model) != self.model
        ):
            raise ValueError("query and indexing configuration disagree")

    async def backlog(self, session: Session) -> int:
        version = await self.store.version(session)
        return version.change_seq - version.indexed_through

    async def run_once(self, session: Session) -> int:
        version = await self.store.version(session)
        progress = version.indexed_through
        if progress == version.change_seq:
            return progress
        changes = await self.store.changes(
            "index", session, progress, min(self.batch_size, version.change_seq - progress)
        )
        if not changes:
            raise ValueError(f"missing change at {progress+1}")
        return await self._commit(changes, version, progress)

    async def process(
        self, changes: tuple[Change, ...], version: ScopeVersion, progress: int
    ) -> int:
        """Accept only a contiguous, committed batch, even if supplied externally."""
        current = await self.store.version(version)
        if current.indexed_through != progress:
            return current.indexed_through
        if not changes:
            return progress
        if len(changes) > self.batch_size or changes != await self.store.changes(
            "index", version, progress, len(changes)
        ):
            raise ValueError("uncommitted or out-of-order batch")
        return await self._commit(changes, version, progress)

    async def _commit(
        self, changes: tuple[Change, ...], version: ScopeVersion, progress: int
    ) -> int:
        if progress != version.indexed_through or version.index_version not in (
            None,
            self.index_version,
        ):
            raise ValueError("inconsistent snapshot")
        # Only write the final revision for each key. Retire ALL prior revisions:
        # a shorter batch may have died after writing one of the intermediate ones.
        latest: dict[tuple[str, str], LiveEvent] = {}
        for expected, change in enumerate(changes, progress + 1):
            e = change.event
            if (
                expected != change.change_seq
                or expected > version.change_seq
                or e.room_id != version.room_id
                or e.live_session_id != version.live_session_id
            ):
                raise ValueError(f"invalid change at {expected}")
            latest[e.source_type, e.event_id] = e

        async def apply() -> None:
            try:
                batch = []
                for event in latest.values():
                    for chunk in chunks_for(event):
                        batch.append(chunk)
                        if len(batch) == self.batch_size:
                            await self._write(batch)
                            batch = []
                if batch:
                    await self._write(batch)
                for old in _previous(changes):
                    await self.index.retire(old, self.index_version)
            except httpx.HTTPStatusError as exc:
                if not is_retryable_status(exc.response.status_code):
                    raise
                raise ConnectionError("transient index failure") from exc
            except httpx.TransportError as exc:
                raise ConnectionError("index transport unavailable") from exc

        await with_exponential_backoff(
            apply, max_attempts=self.retries + 1, operation_name="live_index_batch"
        )
        through = changes[-1].change_seq
        if await self.store.ack("index", version, through, progress):
            return through
        # A competing writer may have advanced past this batch and retired
        # one of our points before our upsert finished. Remove those stale IDs.
        confirmed = (await self.store.version(version)).indexed_through
        while through < confirmed:
            newer = await self.store.changes(
                "index", version, through, min(self.batch_size, confirmed - through)
            )
            if not newer or newer[0].change_seq != through + 1:
                raise ValueError("missing committed changes")
            for old in _previous(newer):
                await self.index.retire(old, self.index_version)
            through = newer[-1].change_seq
        return confirmed

    async def _write(self, batch: list[LiveChunk]) -> None:
        self._check_provider()
        vectors = await self.embedding.embed([c.text for c in batch])
        self._check_provider()  # lazy model initialization can change dim
        if len(vectors) != len(batch) or any(
            len(v) != self.dim or not any(v) or not all(math.isfinite(x) for x in v)
            for v in vectors
        ):
            raise ValueError("invalid embedding batch")
        for chunk, vector in zip(batch, vectors, strict=True):
            await self.index.upsert(chunk, tuple(vector), self.index_version)
