"""Synthetic inputs for graph and runtime tests. Never import from application code."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.live.contracts import (
    AccessScope,
    Analysis,
    Answer,
    Budget,
    Candidate,
    Capability,
    Claim,
    Coverage,
    Draft,
    Handler,
    Interval,
    LiveCitation,
    LiveContext,
    Target,
    TaskInput,
    TaskResult,
    TaskSpec,
)

PRINCIPAL_ID = "17"
AS_OF = datetime(2026, 12, 12, 10, 10, tzinfo=UTC)
DANMAKU = Target(
    room_id="42",
    live_session_id="501",
    source_type="danmaku",
    from_ms=0,
    to_ms=600000,
    started_at_utc=AS_OF - timedelta(minutes=10),
    ended_at_utc=AS_OF,
)
TRANSCRIPT = DANMAKU.model_copy(update={"source_type": "transcript"})
SCOPE = AccessScope(
    principal_id=PRINCIPAL_ID,
    authz_version="v1",
    ranges=(DANMAKU, TRANSCRIPT),
    expires_at_utc=AS_OF + timedelta(minutes=1),
)
CONTEXT = LiveContext(
    trace_id="sample-01", scope=SCOPE, as_of=AS_OF, timezone="Asia/Shanghai", targets=SCOPE.ranges
)


@dataclass
class Clock:
    seconds: float = 0

    def monotonic(self) -> float:
        return self.seconds

    def now(self) -> datetime:
        return AS_OF + timedelta(seconds=self.seconds)

    def advance(self, seconds: float) -> None:
        self.seconds += seconds


async def fake_handler(
    task: TaskSpec, context: LiveContext, inputs: tuple[TaskInput, ...], budget: Budget
) -> TaskResult:
    refs: tuple[LiveCitation, ...] = ()
    output: Analysis | Answer | Draft
    if task.capability == "draft":
        output = Draft(
            candidates=tuple(
                Candidate(id=f"d{i}", text=f"合成弹幕 {i}", rank=i)
                for i in range(1, (task.count or 1) + 1)
            )
        )
    elif not task.targets:
        return TaskResult(task_id=task.task_id, capability=task.capability, status="empty")
    else:
        target = task.targets[0]
        source = target.model_dump(include={"room_id", "live_session_id", "source_type"})
        if task.capability == "analysis":
            span = Interval(start_ms=target.from_ms, end_ms=target.to_ms)
            output = Analysis(
                window=target,
                message_count=2,
                topics=("Redis",),
                sentiment="活跃",
                processed_through=2,
                coverage=Coverage(**source, covered=(span,)),
            )
        else:
            claim = Claim(claim_id="c1", text="提到了 Redis。", evidence_ids=("e1",))
            refs = (
                LiveCitation(
                    **source,
                    start_ms=target.from_ms,
                    end_ms=target.from_ms + 1,
                    claim_id=claim.claim_id,
                    evidence_id="e1",
                    event_id="9001",
                    revision=1,
                ),
            )
            output = Answer(text=claim.text, claims=(claim,))
    return TaskResult(
        task_id=task.task_id,
        capability=task.capability,
        status="ok",
        typed_output=output,
        evidence_refs=refs,
    )


HANDLERS: dict[Capability, Handler] = {
    "analysis": fake_handler,
    "qa": fake_handler,
    "draft": fake_handler,
}
