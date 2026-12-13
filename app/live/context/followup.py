"""Recognize explicit references to the previous exchange."""

import re
from typing import Literal, NamedTuple

DRAFT_REFERENCE = re.compile(r"上一条|刚才那条|生成的弹幕|第([1-5一二三四五])条")
DRAFT_EDIT = re.compile(r"改|润色|幽默一点|简短一点")
EARLIER_DRAFT = re.compile(r"(?:之前|前面|上次).{0,12}(?:生成|写的).{0,8}弹幕")
TOPIC_REFERENCE = re.compile(r"第([1-9一二三四五六七八九])(个看点|个话题|点)")
AUDIENCE_REFERENCE = re.compile(
    r"(?:观众|弹幕).*(?:对此|对这件事|对这个(?:话题|观点|问题|说法)?"
    r"(?=怎么看|怎么说|有什么|有何|的反应|[？?]|$))"
    r"|(?:对此|对这件事).*(?:观众|弹幕)"
)
_AUDIENCE_TOPIC = re.compile(
    r"(?:观众|弹幕)[^。！？?]*?对(?P<topic>[^，,。！？?]+?)(?:怎么看|怎么说|有什么评价|有何评价|的反应)"
)


EVIDENCE_WINDOW_MS = 20_000
_SPEAKER_REFERENCE = re.compile(
    r"(?:那[，,\s]*)?(?:(?:他|她|主播|讲师)(?:刚才|上一轮)?|刚才)?"
    r"(?:为什?么|为何)(?:要)?(?:这么|这样|那样)说[？?。！!]*"
)
_ELABORATION = re.compile(r"(?:那[，,\s]*)?(?:再)?(?:展开(?:讲|说)(?:讲|说)?|详细说说)[？?。！!]*")
_NAMED_TOPIC = re.compile(
    r'[「“『"]([^」”』"]+)[」”』"]|(?:提到过?|说到过?)\s*([a-z0-9][a-z0-9_.+-]*|[\u4e00-\u9fff]+)',
    re.I,
)


def named_topic(message: str) -> str | None:
    if audience := _AUDIENCE_TOPIC.search(message):
        topic = audience["topic"].strip().removeprefix("这个").strip()
        if topic not in ("", "此", "这件事", "话题", "观点", "问题", "说法"):
            return topic
    match = _NAMED_TOPIC.search(message)
    return (match[1] or match[2].rstrip(".")) if match else None


class FollowUp(NamedTuple):
    kind: Literal["draft", "qa", "topic", "audience", "speaker"]
    position: int | None
    earlier_draft: bool = False


def _position(number: str | None) -> int | None:
    if number is None:
        return None
    return "一二三四五六七八九".index(number) if number in "一二三四五六七八九" else int(number) - 1


def follow_up(message: str) -> FollowUp | None:
    before, sep, after = message.replace("：", ":").partition(":")
    match = DRAFT_REFERENCE.search(before)
    earlier_draft = bool(EARLIER_DRAFT.search(before))
    if (match or earlier_draft) and DRAFT_EDIT.search(before):
        if sep and after.strip():
            return None
        return FollowUp("draft", _position(match[1] if match else None), earlier_draft)
    if (match := TOPIC_REFERENCE.search(message)) and re.search(
        r"刚才|上一轮|提到|展开|继续|是什么", message
    ):
        return FollowUp("topic" if match[2] == "个话题" else "qa", _position(match[1]))
    if _SPEAKER_REFERENCE.fullmatch(message):
        return FollowUp("speaker", None)
    if _ELABORATION.fullmatch(message):
        return FollowUp("qa", None)
    if AUDIENCE_REFERENCE.search(message) and not named_topic(message):
        return FollowUp("audience", None)
    return None
