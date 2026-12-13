"""Short-lived, single-session conversation contracts. History never grants access."""

import json
from datetime import timedelta
from typing import NamedTuple, Protocol

from app.live.context import contains_target
from app.live.contracts import (
    Analysis,
    Answer,
    Candidate,
    Claim,
    Draft,
    Id,
    LiveCitation,
    LiveContext,
    LiveRequest,
    LiveResult,
    Session,
    Target,
    Text,
    Utc,
)
from app.live.contracts.core import Contract

from .followup import FollowUp, named_topic

MAX_TURNS = 5
MAX_AGE = timedelta(minutes=30)
HISTORY_TOKEN_LIMIT = 2048  # Per model call, not a limit on serialized storage.


class ConversationKey(Session):
    principal_id: Id
    conversation_id: Text


def conversation_key(context: LiveContext) -> ConversationKey | None:
    """Use only the resolved identity and targets, never raw request selectors."""
    sessions = {(t.room_id, t.live_session_id) for t in context.targets}
    if context.conversation_id is None or len(sessions) != 1:
        return None
    room_id, session_id = sessions.pop()
    return ConversationKey(
        principal_id=context.scope.principal_id,
        room_id=room_id,
        live_session_id=session_id,
        conversation_id=context.conversation_id,
    )


class ConversationTurn(Contract):
    key: ConversationKey
    as_of: Utc
    authz_version: Text
    targets: tuple[Target, ...]
    user_message: Text
    assistant_answer: Text
    partial: bool
    claims: tuple[Claim, ...]
    analysis: Analysis | None
    candidates: tuple[Candidate, ...]
    citations: tuple[LiveCitation, ...]
    subject: Text | None = None
    focus_claim_id: Text | None = None


class ConversationStore(Protocol):
    async def recent(self, key: ConversationKey) -> tuple[ConversationTurn, ...]:
        """Return up to MAX_TURNS in chronological order, before scope and evidence checks."""
        ...

    async def append(self, turn: ConversationTurn) -> None:
        """Append one completed exchange, trim to MAX_TURNS and renew inactivity TTL."""
        ...


def build_turn(
    context: LiveContext,
    request: LiveRequest,
    result: LiveResult,
    *,
    previous: ConversationTurn | None = None,
) -> ConversationTurn | None:
    """Project the final result only after runtime authorization and evidence checks."""
    key = conversation_key(context)
    if key is None or result.kind != "TASK" or result.status not in ("ok", "partial"):
        return None

    claims: list[Claim] = []
    candidates: list[Candidate] = []
    analysis = None
    for task in result.results:
        output = task.typed_output
        if isinstance(output, Answer):
            claims.extend(output.claims)
        elif isinstance(output, Analysis):
            analysis = output
        elif isinstance(output, Draft):
            candidates.extend(output.candidates)
    if not (claims or analysis or candidates):
        return None

    draft_from = previous if context.draft_source else None
    anchor = context.qa_anchor
    focus_claim_id = next(
        (
            ref.claim_id
            for ref in result.citations
            if anchor and ref.evidence_id == anchor.evidence_id
        ),
        None,
    )
    inherited_subject = (
        previous.subject
        if previous and (previous.subject == context.qa_subject or focus_claim_id)
        else None
    )
    return ConversationTurn(
        key=key,
        as_of=context.as_of,
        authz_version=context.scope.authz_version,
        targets=draft_from.targets if draft_from else context.targets,
        user_message=request.message,
        assistant_answer=result.answer,
        partial=result.status == "partial",
        claims=tuple(claims),
        analysis=draft_from.analysis if draft_from else analysis,
        candidates=tuple(candidates),
        citations=draft_from.citations if draft_from else result.citations,
        subject=(named_topic(request.message) or inherited_subject) if claims else None,
        focus_claim_id=focus_claim_id,
    )


def eligible_turns(
    context: LiveContext, history: tuple[ConversationTurn, ...]
) -> tuple[ConversationTurn, ...]:
    """Filter before resolving references. Recheck evidence revisions before using facts."""
    key = conversation_key(context)
    scope = context.scope
    if key is None or scope.expires_at_utc <= context.as_of:
        return ()
    return tuple(
        turn
        for turn in history[-MAX_TURNS:]
        if turn.key == key
        and turn.authz_version == scope.authz_version
        and context.as_of - MAX_AGE <= turn.as_of <= context.as_of
        and all(any(contains_target(g, t) for g in scope.ranges) for t in turn.targets)
    )


class FollowUpMaterial(NamedTuple):
    text: str
    citations: tuple[LiveCitation, ...] = ()
    topic_window: Target | None = None

    @property
    def anchor(self) -> LiveCitation | None:
        times = {(ref.start_ms, ref.end_ms) for ref in self.citations}
        return self.citations[0] if len(times) == 1 else None


def select_material(turn: ConversationTurn, reference: FollowUp) -> FollowUpMaterial | None:
    options: tuple[Candidate | Claim | str, ...]
    topic_window = None
    if reference.kind == "draft":
        options = turn.candidates
    elif reference.kind == "audience" and turn.subject:
        options = (turn.subject,)
    elif reference.kind == "speaker":
        speech = {ref.claim_id for ref in turn.citations if ref.source_type == "transcript"}
        options = tuple(claim for claim in turn.claims if claim.claim_id in speech)
    elif turn.analysis and (reference.kind == "topic" or not turn.claims):
        options = turn.analysis.topics
        topic_window = turn.analysis.window
    else:
        options = turn.claims
    index = reference.position
    if index is None and reference.kind in ("qa", "speaker") and turn.focus_claim_id:
        index = next(
            (
                j
                for j, item in enumerate(options)
                if isinstance(item, Claim) and item.claim_id == turn.focus_claim_id
            ),
            None,
        )
    if index is None and len(options) == 1:
        index = 0
    if index is None or index >= len(options):
        return None
    item = options[index]
    text = item if isinstance(item, str) else item.text
    if len(json.dumps(text, ensure_ascii=False).encode()) > HISTORY_TOKEN_LIMIT:
        return None
    if isinstance(item, Claim) and reference.kind != "audience":
        refs = tuple(
            ref
            for ref in turn.citations
            if ref.claim_id == item.claim_id
            and ref.evidence_id in item.evidence_ids
            and (reference.kind != "speaker" or ref.source_type == "transcript")
        )
        return FollowUpMaterial(text, refs)
    return FollowUpMaterial(text, topic_window=topic_window)
