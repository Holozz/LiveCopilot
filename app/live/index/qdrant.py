"""Native BM25 and named dense search via the Qdrant REST Query API."""

import json
import math
import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from typing import Any, Literal
from uuid import NAMESPACE_URL, uuid5

import httpx

from app.core.time import utcnow
from app.live.contracts import (
    AccessScope,
    ChunkRef,
    IndexHit,
    IndexResult,
    Limits,
    LiveChunk,
    Mode,
    Source,
    Target,
)
from app.providers.base import EmbeddingProvider
from app.providers.embeddings import HashEmbeddingProvider

Body = dict[str, Any]
Channel = Literal["keyword", "dense"]
Retry = Callable[[Literal["embedding_failed", "query_failed"]], Awaitable[Channel | None]]

_FIELDS: Body = {
    "room_id": "keyword",
    "live_session_id": "keyword",
    "source_type": "keyword",
    "index_version": "keyword",
    "start_ms": "integer",
    "end_ms": "integer",
    "text": {
        "type": "text",
        "tokenizer": "multilingual",
        "lowercase": True,
        "scoring": {"type": "bm25"},
    },
}


def _source(item: Source) -> tuple[str, str, str]:
    return item.room_id, item.live_session_id, item.source_type


def _validate_events(chunk: LiveChunk) -> None:
    if any(_source(e) != _source(chunk) for e in chunk.events):
        raise ValueError("chunk contains events from another source")


def _validate_vector(vector: Sequence[float], dim: int) -> None:
    if (
        len(vector) != dim
        or not any(vector)
        or not all(type(x) in (float, int) and math.isfinite(x) for x in vector)
    ):
        raise ValueError("invalid embedding")


def _windows(scope: AccessScope, filters: tuple[Target, ...]) -> list[tuple[Target, Target]]:
    if not filters:
        raise PermissionError("missing index scope")
    pairs: list[tuple[Target, Target]] = []
    for f in filters:
        matches = [
            g
            for g in scope.ranges
            if _source(g) == _source(f)
            and g.started_at_utc == f.started_at_utc
            and g.from_ms <= f.from_ms
            and f.to_ms <= g.to_ms
        ]
        if not matches:
            raise PermissionError("ungranted index range")
        pairs.extend((g, f) for g in matches)
    return pairs


def _prefilter(windows: list[tuple[Target, Target]], version: str) -> Body:
    # A chunk must overlap the requested window and be entirely inside ONE grant.
    groups = []
    for grant, target in windows:
        eq = {
            "room_id": target.room_id,
            "live_session_id": target.live_session_id,
            "source_type": target.source_type,
            "index_version": version,
        }
        groups.append(
            {
                "must": [
                    *[{"key": k, "match": {"value": v}} for k, v in eq.items()],
                    {"key": "start_ms", "range": {"gte": grant.from_ms, "lt": target.to_ms}},
                    {"key": "end_ms", "range": {"gt": target.from_ms, "lte": grant.to_ms}},
                ]
            }
        )
    return {"should": groups}


def _query(
    query: str, vector: Sequence[float] | None, mode: Mode, limits: Limits, where: Body
) -> Body:
    keyword = {"query": {"text": query}, "using": "text", "filter": where, "limit": limits.sparse_k}
    dense = {"query": vector, "using": "dense", "filter": where, "limit": limits.dense_k}
    if mode == "hybrid":
        return {
            "prefetch": [keyword, dense],
            "query": {"rrf": {"k": 2}},
            "limit": limits.fusion_k,
            "with_payload": True,
        }
    return {**(keyword if mode == "keyword" else dense), "with_payload": True}


def _failed(timeout: bool = False) -> IndexResult:
    return IndexResult(
        status="unavailable",
        items=(),
        channels=(),
        fusion="none",
        warnings=("timeout" if timeout else "unavailable",),
    )


class QdrantIndex:
    """Bind one generation to a dedicated collection. Retry callback must reserve budget."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        embedding: EmbeddingProvider,
        *,
        model: str,
        index_version: str,
        approve_retry: Retry | None = None,
        clock: Callable[[], datetime] = utcnow,
    ):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", index_version):
            raise ValueError("unsafe index generation")
        if isinstance(embedding, HashEmbeddingProvider) or embedding.dim <= 0 or not model.strip():
            raise ValueError("a named embedding provider is required")
        self.client = client
        self.embedding = embedding
        self.version = index_version
        self.path = f"/collections/livecopilot_chunks_{index_version}"
        self.dim = embedding.dim
        self.metadata = {"model": model, "index_version": index_version, "schema": "live-chunk-v1"}
        self.approve_retry = approve_retry
        self.clock = clock
        self.ready = False

    async def _request(self, method: str, suffix: str = "", body: Body | None = None) -> Any:
        response = await self.client.request(method, self.path + suffix, json=body)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or data.get("status") != "ok" or "result" not in data:
            raise ValueError("invalid Qdrant response")
        return data["result"]

    async def initialize(self, *, create: bool = False) -> None:
        """Only bootstrap a missing collection on explicit request. Never alter a legacy index."""
        self.ready = False
        try:
            info = await self._request("GET")
        except httpx.HTTPStatusError as exc:
            if not create or exc.response.status_code != 404:
                raise
            await self._request(
                "PUT",
                body={
                    "vectors": {"dense": {"size": self.dim, "distance": "Cosine"}},
                    "metadata": self.metadata,
                },
            )
            for name, schema in _FIELDS.items():
                await self._request(
                    "PUT", "/index?wait=true", {"field_name": name, "field_schema": schema}
                )
            info = await self._request("GET")
        config = info["config"]
        dense = config["params"]["vectors"]["dense"]
        if (
            config.get("metadata") != self.metadata
            or dense["size"] != self.dim
            or dense["distance"] != "Cosine"
        ):
            raise ValueError("incompatible Qdrant collection")
        for key, expected in _FIELDS.items():
            actual = info["payload_schema"].get(key, {})
            if isinstance(expected, str):
                if actual.get("data_type") != expected:
                    raise ValueError(f"incompatible index field {key}")
            else:
                params = actual.get("params") or {}
                scoring = params.get("scoring") or {}
                if (
                    actual.get("data_type") != "text"
                    or params.get("tokenizer") != "multilingual"
                    or params.get("lowercase") is not True
                    or scoring.get("type") != "bm25"
                ):
                    raise ValueError("incompatible text scoring")
        self.ready = True

    def _point_id(self, chunk: ChunkRef) -> str:
        key = (*_source(chunk), chunk.chunk_id, chunk.chunk_revision, self.version)
        return str(uuid5(NAMESPACE_URL, json.dumps(key, separators=(",", ":"))))

    async def _write(self, suffix: str, body: Body, version: str) -> None:
        if not self.ready or version != self.version:
            raise ValueError("index generation unavailable")
        result = await self._request(
            "POST" if suffix else "PUT", f"/points{suffix}?wait=true", body
        )
        if result["status"] != "completed":
            raise RuntimeError("Qdrant write not confirmed")

    async def upsert(self, chunk: LiveChunk, vector: tuple[float, ...], index_version: str) -> None:
        _validate_events(chunk)
        _validate_vector(vector, self.dim)
        payload = {**chunk.model_dump(mode="json"), "index_version": index_version}
        point = {"id": self._point_id(chunk), "vector": {"dense": vector}, "payload": payload}
        await self._write("", {"points": [point]}, index_version)

    async def retire(self, chunk: ChunkRef, index_version: str) -> None:
        await self._write("/delete", {"points": [self._point_id(chunk)]}, index_version)

    def _hits(
        self, data: Body, windows: list[tuple[Target, Target]], limit: int
    ) -> tuple[IndexHit, ...]:
        points = data["points"]
        if not isinstance(points, list) or len(points) > limit:
            raise ValueError("invalid query result length")
        hits = []
        for rank, point in enumerate(points, 1):
            payload = dict(point["payload"])
            if payload.pop("index_version") != self.version:
                raise ValueError("wrong generation")
            chunk = LiveChunk.model_validate(payload)
            _validate_events(chunk)
            if point["id"] != self._point_id(chunk) or not any(
                _source(chunk) == _source(f)
                and g.from_ms <= chunk.start_ms
                and chunk.end_ms <= g.to_ms
                and chunk.start_ms < f.to_ms
                and f.from_ms < chunk.end_ms
                for g, f in windows
            ):
                raise ValueError("invalid index hit")
            hits.append(IndexHit(chunk=chunk, score=point["score"], rank=rank))
        return tuple(hits)

    async def search(
        self,
        scope: AccessScope,
        filters: tuple[Target, ...],
        query: str,
        mode: Mode,
        limits: Limits,
    ) -> IndexResult:
        if not query.strip() or mode not in {"keyword", "dense", "hybrid"}:
            raise ValueError("invalid index query")
        windows = _windows(scope, filters)
        if self.clock() >= scope.expires_at_utc:
            raise PermissionError("expired access scope")
        if not self.ready:
            return _failed()
        where = _prefilter(windows, self.version)
        actual = mode
        vector = None
        if mode != "keyword":
            try:
                [vector] = await self.embedding.embed([query])
                _validate_vector(vector, self.dim)
            except Exception as exc:
                if (
                    mode != "hybrid"
                    or not self.approve_retry
                    or await self.approve_retry("embedding_failed") != "keyword"
                ):
                    return _failed(isinstance(exc, TimeoutError | httpx.TimeoutException))
                actual = "keyword"
        while True:
            if self.clock() >= scope.expires_at_utc:
                raise PermissionError("expired access scope")
            body = _query(query, vector, actual, limits, where)
            try:
                result = await self._request("POST", "/points/query", body)
                hits = self._hits(result, windows, body["limit"])[: limits.fusion_k]
            except httpx.HTTPError as exc:
                if actual == "hybrid" and self.approve_retry:
                    retry = await self.approve_retry("query_failed")
                    if retry in ("keyword", "dense"):
                        actual = retry
                        continue
                return _failed(isinstance(exc, httpx.TimeoutException))
            except (KeyError, ValueError, TypeError, OverflowError):
                return _failed()
            if self.clock() >= scope.expires_at_utc:
                raise PermissionError("expired access scope")
            return IndexResult(
                items=hits,
                channels=("keyword", "dense") if actual == "hybrid" else (actual,),
                fusion="server_rrf" if actual == "hybrid" else "none",
                status="partial" if actual != mode else "ok" if hits else "empty",
                warnings=("degraded",) if actual != mode else (),
            )
