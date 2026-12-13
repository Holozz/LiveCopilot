"""Typed graph boundaries. The graph validates dependencies and authorization before dispatch."""

from typing import Literal, Self

from pydantic import Field, model_validator

from .core import (
    Contract,
    Count,
    Coverage,
    ErrorCode,
    LiveCitation,
    Positive,
    Target,
    Text,
    WarningCode,
)

Capability = Literal["analysis", "qa", "draft"]
Kind = Literal["REFUSE", "DIRECT", "CLARIFY", "TASK"]
TaskStatus = Literal["ok", "partial", "empty", "unavailable", "failed", "skipped", "cancelled"]
Stage = Literal["guard", "route", "plan", "analysis", "qa", "draft", "replan", "verify", "merge"]
StageStatus = Literal["started", "completed", "failed", "skipped", "cancelled"]


class Usage(Contract):
    tool_calls: Count = 0
    model_calls: Count = 0
    tokens: Count = 0
    estimated: bool = False
    physical_calls: Count | None = None


class RouteDecision(Contract):
    kind: Kind
    reason_code: ErrorCode | None = None
    missing_fields: tuple[Text, ...] = ()
    capabilities: tuple[Capability, ...] = ()
    targets: tuple[Target, ...] = ()

    @model_validator(mode="after")
    def valid_decision(self) -> Self:
        if (self.kind == "TASK") != bool(self.capabilities):
            raise ValueError("only TASK requires capabilities")
        if self.kind == "CLARIFY" and not self.missing_fields:
            raise ValueError("clarification needs missing fields")
        return self


class InputRef(Contract):
    task_id: Text
    field: Literal["window", "topics", "sentiment", "claims"]
    allow_partial: bool = False


class TaskSpec(Contract):
    task_id: Text
    capability: Capability
    goal: Text
    targets: tuple[Target, ...]
    depends_on: tuple[Text, ...] = ()
    inputs: tuple[InputRef, ...] = ()
    style: Text | None = None
    count: Positive | None = None


class TaskPlan(Contract):
    tasks: tuple[TaskSpec, ...] = Field(min_length=1)
    plan_revision: Positive = 1


class Analysis(Contract):
    capability: Literal["analysis"] = "analysis"
    window: Target
    message_count: Count
    topics: tuple[Text, ...] = ()
    sentiment: Text | None = None
    processed_through: Count
    coverage: Coverage


class Claim(Contract):
    claim_id: Text
    text: Text
    evidence_ids: tuple[Text, ...] = Field(min_length=1)


class Answer(Contract):
    capability: Literal["qa"] = "qa"
    text: Text
    claims: tuple[Claim, ...] = ()
    gaps: tuple[Text, ...] = ()


class Candidate(Contract):
    id: Text
    text: Text
    rank: Positive


class Draft(Contract):
    capability: Literal["draft"] = "draft"
    candidates: tuple[Candidate, ...] = Field(min_length=1)


class TaskInput(Contract):
    """Projected public fields only. Unselected fields stay empty."""

    task_id: Text
    window: Target | None = None
    topics: tuple[Text, ...] = ()
    sentiment: Text | None = None
    claims: tuple[Claim, ...] = ()


class TaskResult(Contract):
    task_id: Text
    capability: Capability
    status: TaskStatus
    typed_output: Analysis | Answer | Draft | None = Field(default=None, discriminator="capability")
    evidence_refs: tuple[LiveCitation, ...] = ()
    warnings: tuple[WarningCode, ...] = ()
    error_code: ErrorCode | None = None
    usage: Usage = Usage()

    @model_validator(mode="after")
    def valid_output(self) -> Self:
        if self.typed_output is not None:
            if self.typed_output.capability != self.capability:
                raise ValueError("capability and output disagree")
            if self.status not in ("ok", "partial"):
                raise ValueError("unsuccessful task cannot publish output")
        elif self.status == "ok":
            raise ValueError("successful task requires output")
        if self.status not in ("ok", "partial") and self.evidence_refs:
            raise ValueError("unsuccessful task cannot publish evidence")
        return self


class LiveResult(Contract):
    trace_id: Text
    conversation_id: Text | None = None
    kind: Kind
    status: TaskStatus | Literal["refused", "clarify"]
    answer: str
    results: tuple[TaskResult, ...] = ()
    citations: tuple[LiveCitation, ...] = ()
    missing_fields: tuple[Text, ...] = ()
    warnings: tuple[WarningCode, ...] = ()
    error_code: ErrorCode | None = None
    usage: Usage = Usage()
    elapsed_ms: Count = 0

    @model_validator(mode="after")
    def valid_terminal(self) -> Self:
        if self.kind != "TASK" and (self.results or self.citations):
            raise ValueError("non-task response cannot publish artifacts")
        if (self.kind == "REFUSE") != (self.status == "refused"):
            raise ValueError("refusal kind and status disagree")
        if (self.kind == "CLARIFY") != (self.status == "clarify"):
            raise ValueError("clarification kind and status disagree")
        if self.kind == "CLARIFY" and not self.missing_fields:
            raise ValueError("clarification needs missing fields")
        return self
