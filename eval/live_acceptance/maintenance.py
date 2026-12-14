"""Measure maintenance components separately; not an end-to-end speed ratio."""

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from app.live.index import QdrantIndex
from app.retrieval.bm25 import BM25Retriever
from app.schemas.retrieval import RetrievedChunk
from eval.live_acceptance.retrieval import DATA, ENCODER, MODEL, Encoder, chunk


def document(key, text):
    return RetrievedChunk(
        chunk_id=str(key), document_id=str(key), title="live", content=text, score=0
    )


async def measure(index, encoder):
    texts = list(json.loads(DATA.read_bytes())["chunks"].values())
    vectors = await encoder.embed(texts)
    docs = []
    result = []
    BM25Retriever([document(1, texts[0])])
    for size in (1000, 10000, 50000, 100000):
        while len(docs) < size:
            points = []
            for i in range(len(docs), min(len(docs) + 500, size)):
                pos = i % len(texts)
                c = chunk(str(i + 1), texts[pos])
                docs.append(document(i + 1, c.text))
                points.append(
                    {
                        "id": index._point_id(c),
                        "vector": {"dense": vectors[pos]},
                        "payload": dict(c.model_dump(mode="json"), index_version=index.version),
                    }
                )
            await index._write("", {"points": points}, index.version)
        batch = [chunk(str(i + 1), texts[i % len(texts)]) for i in range(size, size + 100)]
        docs.extend(document(c.chunk_id, c.text) for c in batch)
        bm = BM25Retriever()
        start = perf_counter()
        bm.build(docs)
        rebuild = perf_counter() - start
        del bm
        start = perf_counter()
        for i, c in enumerate(batch, size):
            await index.upsert(c, tuple(vectors[i % len(texts)]), index.version)
        writes = perf_counter() - start
        count = await index._request("POST", "/points/count", {"exact": True})
        if count["count"] != size + 100:
            raise RuntimeError(count)
        result.append(
            dict(
                existing=size,
                added=100,
                verified=count["count"],
                rebuild_ms=round(rebuild * 1000, 2),
                unified_write_ms=round(writes * 1000, 2),
            )
        )
        print(result[-1], flush=True)
    return result


async def main(args):
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:16433", trust_env=False, timeout=90
    ) as client:
        with subprocess.Popen(
            [args.encoder_python, "-c", ENCODER, MODEL],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as process:
            encoder = Encoder(process)
            index = QdrantIndex(client, encoder, model=MODEL, index_version="scale_" + uuid4().hex)
            await index.initialize(create=True)
            try:
                result = await measure(index, encoder)
            finally:
                (await client.delete(index.path)).raise_for_status()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-python", default=sys.executable)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
