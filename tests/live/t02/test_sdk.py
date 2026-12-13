"""Optional, entirely in-process Qdrant Python SDK 1.20 compatibility checks."""

import unittest
from importlib.metadata import PackageNotFoundError, version

from eval.live_qdrant_probe.examples import VECTOR, WINDOW, payloads, xy_control
from eval.live_qdrant_probe.probe import COLLECTION, DIM, INDEXES, Limits, parse_points, query_body

try:
    SDK_VERSION = version("qdrant-client")
except PackageNotFoundError:
    SDK_VERSION = None


@unittest.skipUnless(SDK_VERSION == "1.20.0", "requires isolated qdrant-client 1.20.0")
class SDKTests(unittest.TestCase):
    def setUp(self):
        from qdrant_client import QdrantClient, models

        self.models = models
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)

    def test_candidate_schemas(self):
        self.models.CreateCollection.model_validate(COLLECTION)
        for key, schema in INDEXES.items():
            self.models.CreateFieldIndex(field_name=key, field_schema=schema)
        req = self.models.QueryRequest.model_validate(query_body("Redis", VECTOR, WINDOW, Limits()))
        self.assertIsInstance(req.prefetch[0].query, self.models.TextQuery)
        self.assertIsInstance(req.query, self.models.RrfQuery)

    def test_existing_unnamed_dense_migration(self):
        self.assertFalse(hasattr(self.client, "search"))
        self.client.create_collection(
            "old", vectors_config=self.models.VectorParams(size=DIM, distance="Cosine")
        )
        self.client.upsert(
            "old",
            points=[
                self.models.PointStruct(id=1, vector=VECTOR, payload={"chunk_id": "old-chunk"})
            ],
        )
        hits = self.client.query_points(
            collection_name="old", query=VECTOR, limit=1, with_payload=True
        ).points
        self.assertEqual(hits[0].payload["chunk_id"], "old-chunk")
        self.assertAlmostEqual(hits[0].score, 1.0)

    def create_word_collection(self):
        # SDK local mode cannot run multilingual. Only this control substitutes default words.
        m = self.models
        config = m.CreateCollection.model_validate(COLLECTION)
        self.client.create_collection("t02", vectors_config=config.vectors)
        self.client.create_payload_index(
            "t02",
            field_name="text",
            field_schema=m.TextIndexParams(**{**INDEXES["text"], "tokenizer": "word"}),
        )

    def test_local_xy_reversal(self):
        self.create_word_collection()
        m = self.models
        # Equal word counts. X has five matches, Y one, D1–D4 have none.
        points = []
        for i, name in enumerate(["X", "A", "B", "C", "Y", "D1", "D2", "D3", "D4"]):
            matches = max(0, 5 - i)
            text = "Redis " * matches + "other " * (5 - matches)
            payload = {**payloads()[0], "chunk_id": name, "text": text}
            # X, A, B, C score 0 on dense. Y scores 0.6 behind D1–D4.
            vector = [0.6, 0.8] if name == "Y" else [0.0, 1.0]
            dense = VECTOR if name.startswith("D") else vector + [0.0] * (DIM - 2)
            points.append(m.PointStruct(id=i, vector={"dense": dense}, payload=payload))
        self.client.upsert("t02", points=points)
        for k, case in [(2, "server_default"), (61, "server_k61")]:
            body = query_body("Redis", VECTOR, WINDOW, Limits(5, 5, 9, 2))
            body["query"]["rrf"]["k"] = k
            req = m.QueryRequest.model_validate(body)
            result = self.client.query_points(
                "t02", query=req.query, prefetch=req.prefetch, limit=req.limit
            )
            scores = {p.payload["chunk_id"]: p.score for p in result.points}
            for name, expected in xy_control()[case].items():
                self.assertAlmostEqual(scores[name], expected)
            order = [name for name in scores if name in ("X", "Y")]
            self.assertEqual(order, ["X", "Y"] if k == 2 else ["Y", "X"])

    def test_local_word_prefetch_update_and_delete(self):
        self.create_word_collection()
        m = self.models
        other = [0.0, 1.0] + [0.0] * (DIM - 2)
        points = [
            m.PointStruct(id=i, vector={"dense": other if i in (1, 3) else VECTOR}, payload=p)
            for i, p in enumerate(payloads(), 1)
        ]
        self.client.upsert("t02", points=points)
        self.client.upsert("t02", points=points)
        self.assertEqual(self.client.count("t02").count, len(points))

        def search(channel=None):
            body = query_body("Redis", VECTOR, WINDOW, Limits(2, 1, 3, 2), channel=channel)
            req = m.QueryRequest.model_validate(body)
            result = self.client.query_points(
                "t02",
                query=req.query,
                using=req.using,
                prefetch=req.prefetch,
                query_filter=req.filter,
                limit=req.limit,
                with_payload=True,
            )
            hits = parse_points(
                {"status": "ok", "result": result.model_dump()}, WINDOW, body["limit"]
            )
            return {h.chunk_id: h.retrieval_score for h in hits}

        self.assertEqual(set(search("keyword")), {"t1", "t3"})
        self.assertEqual(search("dense"), {"t2": 1.0})
        fused = search()
        self.assertEqual(set(fused), {"t1", "t2", "t3"})
        self.assertAlmostEqual(fused["t2"], 0.5)
        self.assertAlmostEqual(sum(fused.values()), 1 + 1 / 3)

        points[0].payload["text"] = "修订后的文本"
        self.client.upsert("t02", points=[points[0]])
        self.assertEqual(set(search("keyword")), {"t3"})
        self.client.delete("t02", points_selector=[3])
        self.assertEqual(search("keyword"), {})
        self.assertEqual(search(), {"t2": 0.5})
