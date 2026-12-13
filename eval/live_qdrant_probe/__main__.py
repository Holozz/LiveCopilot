"""Print a self-contained mock run and REST examples. Never connect to a server."""

import asyncio
import json
from dataclasses import asdict

from .examples import QUERY, VECTOR, WINDOW, payloads, xy_control
from .probe import COLLECTION, INDEXES, Body, Limits, probe


async def main() -> None:
    samples = payloads()
    response = {
        "status": "ok",
        "result": {
            "points": [
                {"id": 1, "score": 0.5, "payload": samples[0]},
                {"id": 2, "score": 0.333333, "payload": samples[1]},
            ]
        },
    }
    requests = []

    async def query_api(body: Body) -> Body:
        requests.append(body)
        return response

    async def embed(texts: list[str]) -> list[list[float]]:
        return [VECTOR for _ in texts]

    async def rerank(query: str, docs: list[str], *, top_n: int) -> list[tuple[int, float]]:
        return [(1, 0.9), (0, 0.7)][:top_n]

    result = await probe(QUERY, WINDOW, Limits(), embed=embed, query_api=query_api, rerank=rerank)
    report = {
        "mode": "offline_mock",
        "create_collection": COLLECTION,
        "create_indexes": [{"field_name": k, "field_schema": v} for k, v in INDEXES.items()],
        "query_requests": requests,
        "mock_response": response,
        "result": asdict(result),
        "formula_only": xy_control(),
    }
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
