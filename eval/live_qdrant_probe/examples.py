"""Synthetic Chinese transcript fixture and score arithmetic. No retrieval fallback."""

from __future__ import annotations

from .probe import DIM, Body, Window

WINDOW = Window("42", "501", "transcript", 290000, 600000, 300000, 600000)
QUERY = "Redis 缓存击穿"
VECTOR = [1.0] + [0.0] * (DIM - 1)  # shape fixture, not a BGE embedding


def payloads() -> list[Body]:
    def row(key: str, start: int, end: int, text: str, **scope: str) -> Body:
        return {
            **WINDOW.scope,
            **scope,
            "chunk_id": key,
            "start_ms": start,
            "end_ms": end,
            "text": text,
        }

    return [
        row("t1", 299000, 301000, "Redis 缓存击穿可以用互斥锁"),
        row("t2", 400000, 401000, "瑞迪斯 热点键过期时只让一个线程回源"),
        row("t3", 500000, 501000, "Redis 的 TTL 要加随机抖动"),
        row("before", 299000, 300000, QUERY),
        row("after", 600000, 601000, QUERY),
        row("cross", 599999, 600001, QUERY),
        row("source", 310000, 310001, QUERY, source_type="danmaku"),
        row("session", 310000, 310001, QUERY, live_session_id="502"),
        row("room", 310000, 310001, QUERY, room_id="43", live_session_id="503"),
    ]


def xy_control() -> dict[str, dict[str, float]]:
    """X is first in one list. Y is fifth in both. Scores are not served."""
    return {
        "legacy_one_based": {"X": 1 / (60 + 1), "Y": 2 / (60 + 5)},
        "server_default": {"X": 1 / (2 + 0), "Y": 2 / (2 + 4)},
        "server_k61": {"X": 1 / (61 + 0), "Y": 2 / (61 + 4)},
    }
