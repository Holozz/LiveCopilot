"""Storage-neutral event, index and retrieval ports."""

from typing import Literal, Protocol, Self

from pydantic import Field, FiniteFloat, model_validator

from .core import (
    AccessScope,
    Contract,
    Count,
    Coverage,
    EventRef,
    Interval,
    LiveEvent,
    Positive,
    Session,
    Source,
    Target,
    Text,
    WarningCode,
)
from .ports import Budget
from .tasks import Analysis

Mode = Literal["keyword", "dense", "hybrid"]
Granularity = Literal["event", "chunk", "topic", "session"]
SearchStatus = Literal["ok", "empty", "partial", "unavailable"]


class ScopeVersion(Session):
    change_seq: Count
    indexed_through: Count
    content_version: Count
    index_version: Text | None = None
    summary_version: Text | None = None
    sealed: bool


class ChunkRef(Source):
    chunk_id: Text
    chunk_revision: Positive


class LiveChunk(ChunkRef, Interval):
    text: Text
    events: tuple[EventRef, ...] = Field(min_length=1)
    topic_id: Text | None = None
    rule_version: Text


class Evidence(EventRef, Interval):
    evidence_id: Text
    text: Text
    chunk_id: Text | None = None
    topic_id: Text | None = None
    granularity: Granularity
    retrieval_channels: tuple[Literal["sql", "keyword", "dense", "summary"], ...]
    score: FiniteFloat | None = None
    rank: Positive | None = None


class Limits(Contract):
    sparse_k: Positive
    dense_k: Positive
    fusion_k: Positive
    rerank_n: Positive

    @model_validator(mode="after")
    def valid_k(self) -> Self:
        if self.rerank_n > self.fusion_k:
            raise ValueError("rerank_n exceeds fusion_k")
        return self


class SearchSpec(Contract):
    operation: Mode | Literal["range", "neighbors", "associate", "summary"]
    targets: tuple[Target, ...] = Field(min_length=1)
    query: Text | None = None
    anchor_event: EventRef | None = None
    granularity: Granularity = "event"
    limits: Limits | None = None
    page_size: Positive = 100
    cursor: Text | None = None

    @model_validator(mode="after")
    def valid_operation(self) -> Self:
        if self.operation in ("keyword", "dense", "hybrid") and not (self.query and self.limits):
            raise ValueError("ranked search needs query and limits")
        if self.operation == "neighbors" and self.anchor_event is None:
            raise ValueError("neighbors requires an anchor")
        if self.operation == "associate" and len({t.source_type for t in self.targets}) < 2:
            raise ValueError("associate requires multiple sources")
        return self


class EvidencePage(Contract):
    items: tuple[Evidence, ...]
    coverage: tuple[Coverage, ...]
    next_cursor: Text | None = None
    status: SearchStatus
    warnings: tuple[WarningCode, ...] = ()
    versions: tuple[ScopeVersion, ...]


class Retrieval(Protocol):
    async def search(
        self, scope: AccessScope, spec: SearchSpec, budget: Budget
    ) -> EvidencePage: ...


class IndexHit(Contract):
    chunk: LiveChunk
    score: FiniteFloat
    rank: Positive


class IndexResult(Contract):
    items: tuple[IndexHit, ...]
    channels: tuple[Literal["keyword", "dense"], ...]
    fusion: Literal["none", "server_rrf"]
    status: SearchStatus
    warnings: tuple[WarningCode, ...] = ()


class Index(Protocol):
    async def upsert(
        self, chunk: LiveChunk, vector: tuple[float, ...], index_version: str
    ) -> None: ...

    async def retire(self, chunk: ChunkRef, index_version: str) -> None: ...

    async def search(
        self,
        scope: AccessScope,
        filters: tuple[Target, ...],
        query: str,
        mode: Mode,
        limits: Limits,
    ) -> IndexResult: ...


class Cache(Protocol):
    async def get(self, key: str) -> tuple[IndexHit, ...] | None: ...

    async def set(self, key: str, items: tuple[IndexHit, ...]) -> None: ...


class EventPage(Contract):
    items: tuple[LiveEvent, ...]
    coverage: Coverage
    next_cursor: Text | None = None
    version: ScopeVersion


class Change(Contract):
    change_seq: Positive
    event: LiveEvent
    previous: LiveEvent | None = None


class Snapshot(Contract):
    target: Target
    granularity: Granularity
    input_version: Count
    processed_through: Count
    coverage: Coverage
    evidence_refs: tuple[EventRef, ...]
    computation_version: Text


class Window(Snapshot):
    analysis: Analysis


class Summary(Snapshot):
    summary_id: Text
    text: Text
    child_ids: tuple[Text, ...] = ()


class EventStore(Protocol):
    async def append(
        self, event: LiveEvent
    ) -> tuple[Literal["applied", "duplicate", "stale", "conflict"], int]: ...

    async def range(
        self, scope: AccessScope, interval: Target, cursor: str | None, limit: int
    ) -> EventPage: ...

    async def changes(
        self, consumer: str, session: Session, after: int, limit: int
    ) -> tuple[Change, ...]: ...

    async def ack(
        self, consumer: str, session: Session, through: int, expected_version: int
    ) -> bool: ...

    async def version(self, session: Session) -> ScopeVersion: ...

    async def verify(
        self, scope: AccessScope, refs: tuple[EventRef, ...]
    ) -> tuple[LiveEvent, ...]: ...

    async def publish(self, snapshot: Window | Summary) -> None: ...

    async def snapshots(
        self, scope: AccessScope, target: Target, version: ScopeVersion
    ) -> tuple[Window | Summary, ...]: ...


class Consumer(Protocol):
    async def process(
        self, changes: tuple[Change, ...], version: ScopeVersion, progress: int
    ) -> int: ...
