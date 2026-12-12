"""Deterministic tests without application settings, services or optional dependencies."""

import asyncio
import unittest
from dataclasses import replace
from unittest.mock import AsyncMock

from eval.live_qdrant_probe.examples import QUERY, VECTOR, WINDOW, payloads, xy_control
from eval.live_qdrant_probe.probe import Limits, probe, query_body


def response(*rows):
    return {
        "status": "ok",
        "result": {
            "points": [
                {"id": i, "payload": row, "score": 1 / (2 + i)} for i, row in enumerate(rows)
            ],
        },
    }


class RequestTests(unittest.TestCase):
    def test_filter_and_limits(self):
        body = query_body(QUERY, VECTOR, WINDOW, Limits(9, 8, 4, 2))
        keyword, dense = body["prefetch"]
        self.assertEqual((keyword["query"], keyword["using"]), ({"text": QUERY}, "text"))
        self.assertEqual((dense["query"], dense["using"]), (VECTOR, "dense"))
        self.assertEqual((keyword["limit"], dense["limit"], body["limit"]), (9, 8, 4))
        self.assertEqual(body["query"], {"rrf": {"k": 2}})
        self.assertEqual(keyword["filter"], dense["filter"])
        self.assertEqual(
            keyword["filter"]["must"],
            [
                {"key": "room_id", "match": {"value": "42"}},
                {"key": "live_session_id", "match": {"value": "501"}},
                {"key": "source_type", "match": {"value": "transcript"}},
                {"key": "start_ms", "range": {"gte": 290000, "lt": 600000}},
                {"key": "end_ms", "range": {"gt": 300000, "lte": 600000}},
            ],
        )

    def test_reject_invalid_limits_scope_and_dimension(self):
        for args in [(0, 1, 2, 1), (1, 2, 3, 4), (True, 2, 3, 1)]:
            with self.assertRaises(ValueError):
                Limits(*args)
        for fields in [
            {"room_id": ""},
            {"query_start": 289999},
            {"query_end": 600001},
            {"query_end": 300000},
            {"query_start": 300000.5},
        ]:
            with self.assertRaises(ValueError):
                replace(WINDOW, **fields)
        for vector in (VECTOR[:-1], [float("nan"), *VECTOR[1:]], [0.0] * len(VECTOR)):
            with self.assertRaises(ValueError):
                query_body(QUERY, vector, WINDOW, Limits())

    def test_xy_order_reverses(self):
        control = xy_control()
        old, default = control["legacy_one_based"], control["server_default"]
        self.assertLess(old["X"], old["Y"])
        self.assertGreater(default["X"], default["Y"])
        self.assertEqual(old, control["server_k61"])


class ProbeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.rows = payloads()
        self.embed = AsyncMock(return_value=[VECTOR])
        self.ask = AsyncMock(return_value=response(*self.rows[:3]))
        self.rank = AsyncMock(return_value=[(1, 0.9), (0, 0.8)])

    async def search(self, approved_retry=None):
        return await probe(
            QUERY,
            WINDOW,
            Limits(),
            embed=self.embed,
            query_api=self.ask,
            rerank=self.rank,
            approved_retry=approved_retry,
        )

    async def test_one_request_then_rerank(self):
        result = await self.search()
        self.assertEqual(
            (result.status, result.retrieval, result.requests), ("ok", "server_rrf", 1)
        )
        self.assertEqual([h.chunk_id for h in result.candidates], ["t1", "t2", "t3"])
        self.assertEqual([h.chunk_id for h in result.final], ["t2", "t1"])
        self.rank.assert_awaited_once_with(QUERY, [p["text"] for p in self.rows[:3]], top_n=2)

    async def test_empty(self):
        self.ask.return_value = response()
        self.assertEqual((await self.search()).status, "empty")
        self.rank.assert_not_awaited()

    async def test_bad_response_rejected_before_rerank(self):
        for bad in [*self.rows[3:], {**self.rows[0], "start_ms": 289999}]:
            self.ask.return_value = response(self.rows[0], bad)
            result = await self.search("dense")
            self.assertEqual((result.status, result.final, result.requests), ("unavailable", [], 1))
        self.ask.return_value = {"status": "ok", "result": {}}
        self.assertEqual((await self.search()).warnings, ["invalid_response"])
        self.rank.assert_not_awaited()

    async def test_embedding_failed_no_implicit_retry(self):
        self.embed.side_effect = TimeoutError()
        self.assertEqual((await self.search()).status, "unavailable")
        self.ask.assert_not_awaited()
        result = await self.search("keyword")
        self.assertEqual(
            (result.status, result.retrieval, result.requests), ("partial", "keyword", 1)
        )
        self.assertEqual(
            self.ask.await_args.args[0],
            query_body(QUERY, None, WINDOW, Limits(), channel="keyword"),
        )

    async def test_failed_fusion_explicit_dense_retry_only(self):
        self.ask.side_effect = [TimeoutError(), response(*self.rows[:2])]
        result = await self.search("dense")
        self.assertEqual(
            (result.status, result.retrieval, result.requests), ("partial", "dense", 2)
        )
        self.assertEqual(result.warnings, ["query_failed"])
        self.assertEqual(
            self.ask.await_args.args[0],
            query_body(QUERY, VECTOR, WINDOW, Limits(), channel="dense"),
        )

    async def test_failed_fusion_no_inferred_channel(self):
        self.ask.side_effect = TimeoutError("sensitive detail")
        for retry, attempts in [(None, 1), ("keyword", 2)]:
            result = await self.search(retry)
            self.assertEqual(
                (result.status, result.retrieval, result.requests), ("unavailable", None, attempts)
            )
            self.assertNotIn("sensitive", str(result))
        self.rank.assert_not_awaited()

    async def test_reranker_failure_or_invalid_order(self):
        self.rank.side_effect = [TimeoutError(), [(-1, 1), (1, 0)], [(0, 1), (0, 0)]]
        for _ in range(3):
            result = await self.search()
            self.assertEqual((result.status, result.warnings), ("partial", ["rerank_failed"]))
            self.assertEqual(result.final, result.candidates[:2])

    async def test_cancel_never_retries(self):
        self.ask.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.search("keyword")
        self.ask.assert_awaited_once()
        self.rank.assert_not_awaited()
