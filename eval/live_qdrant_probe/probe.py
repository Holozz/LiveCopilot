"""REST request bodies and a single-scope Query API experiment for T06."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal

Body = dict[str, Any]
Channel = Literal["keyword", "dense"]
DIM = 512
COLLECTION = {"vectors": {"dense": {"size": DIM, "distance": "Cosine"}}}
INDEXES: Body = {
    "room_id": "keyword",
    "live_session_id": "keyword",
    "source_type": "keyword",
    "start_ms": "integer",
    "end_ms": "integer",
    "text": {
        "type": "text",
        "tokenizer": "multilingual",
        "lowercase": True,
        "scoring": {"type": "bm25"},
    },
}


@dataclass(frozen=True)
class Window:
    """One complete grant and its requested interval, relative to session start."""

    room_id: str
    live_session_id: str
    source_type: str
    from_ms: int
    to_ms: int
    query_start: int
    query_end: int

    def __post_init__(self) -> None:
        if not all(isinstance(v, str) and v.strip() for v in self.scope.values()):
            raise ValueError("missing scope")
        if not all(
            type(v) is int for v in (self.from_ms, self.to_ms, self.query_start, self.query_end)
        ):
            raise ValueError("expected integer milliseconds")
        if min(self.from_ms, self.query_start) < 0 or not (
            self.from_ms <= self.query_start < self.query_end <= self.to_ms
        ):
            raise ValueError("invalid or unauthorized interval")

    @property
    def scope(self) -> dict[str, str]:
        return {
            "room_id": self.room_id,
            "live_session_id": self.live_session_id,
            "source_type": self.source_type,
        }

    def prefilter(self) -> Body:
        return {
            "must": [
                *[{"key": k, "match": {"value": v}} for k, v in self.scope.items()],
                {"key": "start_ms", "range": {"gte": self.from_ms, "lt": self.query_end}},
                {"key": "end_ms", "range": {"gt": self.query_start, "lte": self.to_ms}},
            ]
        }

    def allows(self, payload: Body) -> bool:
        start, end = payload["start_ms"], payload["end_ms"]
        return (
            all(payload[k] == v for k, v in self.scope.items())
            and type(start) is int
            and type(end) is int
            and self.from_ms <= start < end <= self.to_ms
            and start < self.query_end
            and end > self.query_start
        )


@dataclass(frozen=True)
class Limits:
    sparse_k: int = 6
    dense_k: int = 8
    fusion_k: int = 4
    rerank_n: int = 2

    def __post_init__(self) -> None:
        if any(type(k) is not int or k <= 0 for k in vars(self).values()):
            raise ValueError("all limits must be positive integers")
        if self.rerank_n > self.fusion_k:
            raise ValueError("rerank_n exceeds fusion_k")


def check_vector(vector: list[float]) -> None:
    if len(vector) != DIM or not all(isfinite(x) for x in vector) or not any(vector):
        raise ValueError("invalid BGE vector")


def query_body(
    query: str,
    vector: list[float] | None,
    window: Window,
    limits: Limits,
    *,
    channel: Channel | None = None,
) -> Body:
    """Also emit a single scoped branch for independent controls or an approved retry."""
    if not query.strip():
        raise ValueError("missing query")
    keyword = {
        "query": {"text": query},
        "using": "text",
        "filter": window.prefilter(),
        "limit": limits.sparse_k,
    }
    if channel == "keyword":
        return {**keyword, "with_payload": True}
    if vector is None:
        raise ValueError("missing BGE vector")
    check_vector(vector)
    dense = {
        "query": vector,
        "using": "dense",
        "filter": window.prefilter(),
        "limit": limits.dense_k,
    }
    if channel == "dense":
        return {**dense, "with_payload": True}
    return {
        "prefetch": [keyword, dense],
        "query": {"rrf": {"k": 2}},
        "limit": limits.fusion_k,
        "with_payload": True,
    }


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    text: str
    start_ms: int
    end_ms: int
    retrieval_score: float


def parse_points(response: Body, window: Window, limit: int) -> list[Hit]:
    if response["status"] != "ok":
        raise ValueError("query failed")
    points = response["result"]["points"]
    if not isinstance(points, list) or len(points) > limit:
        raise ValueError("invalid point list")
    hits = []
    for point in points:
        payload = point["payload"]
        if not window.allows(payload):
            raise ValueError("out-of-scope response")
        key, text, score = payload["chunk_id"], payload["text"], point["score"]
        if not all(isinstance(v, str) and v.strip() for v in (key, text)) or not isfinite(score):
            raise ValueError("invalid point")
        hits.append(Hit(key, text, payload["start_ms"], payload["end_ms"], score))
    return hits


@dataclass(frozen=True)
class Result:
    status: str
    retrieval: str | None
    warnings: list[str]
    requests: int
    candidates: list[Hit]
    final: list[Hit]


async def probe(
    query: str,
    window: Window,
    limits: Limits,
    *,
    embed: Callable[[list[str]], Awaitable[list[list[float]]]],
    query_api: Callable[[Body], Awaitable[Body]],
    rerank: Callable[..., Awaitable[list[tuple[int, float]]]],
    approved_retry: Channel | None = None,
) -> Result:
    """The caller reserves budget for any retry. Never infer which prefetch failed."""
    if not query.strip():
        raise ValueError("missing query")
    warnings: list[str] = []
    requests = 0
    vector = None
    try:
        [encoded] = await embed([query])
        check_vector(encoded)
        vector = encoded
    except Exception:
        warnings.append("embedding_failed")
        if approved_retry != "keyword":
            return Result("unavailable", None, warnings, requests, [], [])

    channel: Channel | None = "keyword" if vector is None else None
    while True:
        body = query_body(query, vector, window, limits, channel=channel)
        requests += 1
        try:
            response = await query_api(body)
        except Exception:
            warnings.append("query_failed")
            if channel is None and approved_retry is not None:
                channel = approved_retry
                continue
            return Result("unavailable", None, warnings, requests, [], [])
        try:
            hits = parse_points(response, window, body["limit"])[: limits.fusion_k]
        except (KeyError, TypeError, ValueError):
            return Result("unavailable", None, [*warnings, "invalid_response"], requests, [], [])
        break

    retrieval = channel or "server_rrf"
    if not hits:
        return Result("partial" if warnings else "empty", retrieval, warnings, requests, [], [])
    n = min(len(hits), limits.rerank_n)
    try:
        ranking = await rerank(query, [h.text for h in hits], top_n=n)
        indexes = [
            i for i, score in ranking if type(i) is int and 0 <= i < len(hits) and isfinite(score)
        ]
        if len(ranking) != n or len(set(indexes)) != n:
            raise ValueError("invalid ranking")
        final = [hits[i] for i in indexes]
    except Exception:
        warnings.append("rerank_failed")
        final = hits[:n]
    return Result("partial" if warnings else "ok", retrieval, warnings, requests, hits, final)
