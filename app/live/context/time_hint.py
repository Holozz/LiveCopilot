"""Parse the time expressions shared by live requests and follow-ups."""

import re
from typing import NamedTuple

_NUMBER = r"(?:[0-9]{1,9}|[一二两三四五六七八九十]{1,3})"
_RECENT = re.compile(rf"(?:最近|过去|近)\s*({_NUMBER})\s*分钟")
_RANGE = re.compile(
    rf"第\s*({_NUMBER})\s*(分钟|秒)?\s*(?:到|至|[-~～–—])\s*第?\s*({_NUMBER})\s*(分钟|秒)"
)
_POINT = re.compile(rf"第\s*({_NUMBER})\s*秒")
_DIGITS = {digit: value for value, digit in enumerate("一二三四五六七八九", 1)} | {"两": 2}


class TimeSelection(NamedTuple):
    recent_minutes: int | None = None
    yesterday: bool = False
    offsets: tuple[int, int] | None = None
    point_ms: int | None = None

    @property
    def specified(self) -> bool:
        return self.yesterday or any(
            value is not None for value in (self.recent_minutes, self.offsets, self.point_ms)
        )


def _number(text: str) -> int:
    if text.isdecimal():
        return int(text)
    if text in _DIGITS:
        return _DIGITS[text]
    tens, ten, units = text.partition("十")
    if not ten or (tens and tens not in _DIGITS) or (units and units not in _DIGITS):
        raise ValueError("invalid time number")
    return 10 * _DIGITS.get(tens, 1) + _DIGITS.get(units, 0)


def parse_time(
    text: str, *, include_current: bool = False, include_just_now: bool = False
) -> TimeSelection:
    yesterday = "昨天" in text
    if match := _RANGE.search(text):
        first, first_unit, last, last_unit = match.groups()
        lower = _number(first) * (60_000 if (first_unit or last_unit) == "分钟" else 1000)
        upper = _number(last) * (60_000 if last_unit == "分钟" else 1000)
        if lower >= upper:
            raise ValueError("empty live time range")
        return TimeSelection(yesterday=yesterday, offsets=(lower, upper))
    recent = _RECENT.search(text)
    minutes = _number(recent[1]) if recent else None
    if minutes is not None and not 1 <= minutes <= 9999:
        raise ValueError("invalid lookback")
    if match := _POINT.search(text):
        return TimeSelection(
            recent_minutes=minutes, yesterday=yesterday, point_ms=_number(match[1]) * 1000
        )
    if minutes is not None:
        return TimeSelection(recent_minutes=minutes, yesterday=yesterday)
    if not yesterday and (
        (include_current and ("现在" in text or "目前" in text))
        or (include_just_now and "刚才" in text)
    ):
        return TimeSelection(recent_minutes=5)
    return TimeSelection(yesterday=yesterday)
