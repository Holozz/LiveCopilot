from datetime import timedelta

from app.live.context.followup import follow_up
from app.live.context.memory import (
    ConversationTurn,
    build_turn,
    conversation_key,
    eligible_turns,
    select_material,
)
from app.live.contracts import LiveRequest
from app.live.orchestration import LiveGraph
from app.providers.fake import OfflineLLMProvider
from tests.live.shared.fakes import AS_OF, CONTEXT, DANMAKU, HANDLERS, SCOPE

CHAT = CONTEXT.model_copy(update={"conversation_id": "chat-1"})


async def test_remember_ordered_candidates_and_their_analysis():
    request = LiveRequest(
        message="分析弹幕话题，照着气氛写两条弹幕，另外总结主播发言", conversation_id="chat-1"
    )
    result = await LiveGraph(OfflineLLMProvider()).run(CHAT, request, HANDLERS)
    turn = build_turn(CHAT, request, result)
    assert turn is not None
    assert turn.analysis and turn.analysis.topics == ("Redis",)
    topic = follow_up("刚才提到的第一个话题是什么？")
    assert topic is not None and turn.claims
    material = select_material(turn, topic)
    assert material is not None and material.text == "Redis" and not material.citations
    assert [item.text for item in turn.candidates] == ["合成弹幕 1", "合成弹幕 2"]
    assert ConversationTurn.model_validate_json(turn.model_dump_json()) == turn
    assert conversation_key(CONTEXT) is None
    other = DANMAKU.model_copy(update={"live_session_id": "502"})
    assert conversation_key(CHAT.model_copy(update={"targets": (DANMAKU, other)})) is None


async def test_follow_up_requires_recent_same_chat_and_current_grants():
    request = LiveRequest(message="主播提到了什么", conversation_id="chat-1")
    result = await LiveGraph(OfflineLLMProvider()).run(CHAT, request, HANDLERS)
    turn = build_turn(CHAT, request, result)
    assert turn and turn.claims[0].evidence_ids == (turn.citations[0].evidence_id,)
    expired = turn.model_copy(update={"as_of": AS_OF - timedelta(minutes=31)})
    assert eligible_turns(CHAT, (expired, turn)) == (turn,)
    recent = tuple(
        turn.model_copy(update={"as_of": AS_OF - timedelta(minutes=i)}) for i in range(5, -1, -1)
    )
    assert eligible_turns(CHAT, recent) == recent[1:]
    assert eligible_turns(CHAT.model_copy(update={"conversation_id": "other"}), (turn,)) == ()
    narrowed = SCOPE.model_copy(update={"ranges": (DANMAKU,)})
    assert eligible_turns(CHAT.model_copy(update={"scope": narrowed}), (turn,)) == ()
