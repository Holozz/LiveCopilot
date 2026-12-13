"""Request-scoped identity, time and provenance. No persistence or model dependencies."""

from datetime import datetime, timedelta
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    StringConstraints,
    model_validator,
)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _date_input(value: object) -> object:
    if not isinstance(value, str | datetime):
        raise ValueError("expected a UTC timestamp")
    if isinstance(value, str) and not value.endswith(("Z", "+00:00")):
        raise ValueError("expected a UTC timestamp")
    return value


def _utc(value: datetime) -> datetime:
    if value.utcoffset() != timedelta(0) or value.microsecond % 1000:
        raise ValueError("expected UTC with millisecond precision")
    return value


Utc = Annotated[
    AwareDatetime,
    BeforeValidator(_date_input),
    AfterValidator(_utc),
    PlainSerializer(
        lambda t: t.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        return_type=str,
        when_used="json",
    ),
]
Id = Annotated[str, StringConstraints(pattern=r"^[1-9][0-9]*$")]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Count = Annotated[int, Field(strict=True, ge=0)]
Positive = Annotated[int, Field(strict=True, gt=0)]
SourceType = Literal["transcript", "danmaku", "interaction"]
ErrorCode = Literal[
    "forbidden",
    "unauthenticated",
    "unavailable",
    "invalid_plan",
    "budget_exhausted",
    "timeout",
    "cancelled",
    "failed",
    "guardrail",
    "missing_input",
    "insufficient_evidence",
    "dependency_failed",
    "unsupported",
]
WarningCode = Literal[
    "partial_coverage",
    "stale_evidence",
    "degraded",
    "usage_estimated",
    "budget_exhausted",
    "timeout",
    "unsupported",
    "unavailable",
    "insufficient_evidence",
    "dependency_failed",
]


class LiveRequest(Contract):
    message: Text = Field(max_length=4000)
    room_id: Id | None = None
    live_session_ids: tuple[Id, ...] = ()
    source_types: tuple[SourceType, ...] = ()
    time_hint: Text | None = Field(default=None, max_length=128)
    timezone: Text | None = Field(default=None, max_length=64)
    style: Text | None = Field(default=None, max_length=256)
    conversation_id: Text | None = Field(default=None, max_length=64)


class Session(Contract):
    room_id: Id
    live_session_id: Id


class Source(Session):
    source_type: SourceType


class Target(Source):
    from_ms: Count
    to_ms: Positive
    started_at_utc: Utc
    ended_at_utc: Utc | None = None

    @model_validator(mode="after")
    def valid_range(self) -> Self:
        if self.from_ms >= self.to_ms:
            raise ValueError("empty target interval")
        if self.ended_at_utc is not None:
            duration = self.ended_at_utc - self.started_at_utc
            if self.to_ms > duration // timedelta(milliseconds=1):
                raise ValueError("target extends past session end")
        return self


class AccessScope(Contract):
    principal_id: Id
    authz_version: Text
    ranges: tuple[Target, ...]
    expires_at_utc: Utc


class Interval(Contract):
    start_ms: Count
    end_ms: Positive

    @model_validator(mode="after")
    def valid_interval(self) -> Self:
        if self.start_ms >= self.end_ms:
            raise ValueError("empty interval")
        return self


class EventRef(Source):
    event_id: Text
    revision: Positive


class LiveEvent(EventRef, Interval):
    received_at_utc: Utc
    op: Literal["upsert", "delete"]
    text: Text | None = None

    @model_validator(mode="after")
    def valid_payload(self) -> Self:
        if (self.op == "upsert") != (self.text is not None):
            raise ValueError("only upserts carry text")
        return self


class LiveCitation(EventRef, Interval):
    claim_id: Text
    evidence_id: Text


class LiveContext(Contract):
    trace_id: Text
    conversation_id: Text | None = None
    scope: AccessScope
    as_of: Utc
    timezone: Text
    targets: tuple[Target, ...]
    draft_source: Text | None = None
    qa_subject: Text | None = None
    qa_anchor: LiveCitation | None = None
    qa_source: SourceType | None = None
    explicit_time: bool = False
    time_point_ms: Count | None = None


class Coverage(Source):
    covered: tuple[Interval, ...] = ()
    missing: tuple[Interval, ...] = ()
