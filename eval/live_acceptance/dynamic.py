"""2 x 2 replay: lexical storage and refresh schedule, with a concurrent reader."""

import argparse
import asyncio
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import ceil
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import httpx
from sqlalchemy.ext.asyncio import create_async_engine

from app.live.contracts import AccessScope, LiveEvent, Target
from app.live.index import QdrantIndex
from app.live.index.qdrant import _FIELDS
from app.live.indexing import IndexConsumer
from app.live.storage import SqlEventStore, metadata
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.fusion import reciprocal_rank_fusion
from eval.live_acceptance.benchmark import ranking
from eval.live_acceptance.maintenance import document
from eval.live_acceptance.retrieval import DATA, ENCODER, LIMITS, MODEL, Encoder

SOURCE = dict(room_id="42", live_session_id="501", source_type="transcript")
STEP = 0.25


def distribution(values):
    return dict(
        n=len(values),
        p50_ms=round(median(values), 2),
        p95_ms=round(sorted(values)[ceil(0.95 * len(values)) - 1], 2),
    )


class CachedQueries:
    dim = 512

    def __init__(self, vectors):
        self.vectors = vectors

    async def embed(self, texts):
        return [self.vectors[t] for t in texts]


class WriterEncoder:
    dim = 512

    def __init__(self, encoder):
        self.encoder = encoder

    async def embed(self, texts):
        return await asyncio.to_thread(asyncio.run, self.encoder.embed(texts))


@dataclass
class Snapshot:
    lexical: BM25Retriever
    revisions: dict


async def dense_only(index):
    # The comparison arm keeps the same dense point format and scope filters.
    await index._request(
        "PUT",
        body={
            "vectors": {"dense": {"size": 512, "distance": "Cosine"}},
            "metadata": index.metadata,
        },
    )
    for name, schema in _FIELDS.items():
        if name != "text":
            await index._request(
                "PUT", "/index?wait=true", {"field_name": name, "field_schema": schema}
            )
    index.ready = True


async def replay(store, index, reader, dual, period, data):
    now = datetime.now(UTC).replace(microsecond=0)
    target = Target(**SOURCE, from_ms=0, to_ms=200000, started_at_utc=now - timedelta(minutes=4))
    scope = AccessScope(
        principal_id="17",
        authz_version="replay",
        ranges=(target,),
        expires_at_utc=now + timedelta(minutes=10),
    )
    worker = IndexConsumer(store, index, index.embedding, model=MODEL, index_version=index.version)
    texts = data["chunks"]
    snapshot = Snapshot(BM25Retriever(), {})
    limits = LIMITS.model_copy(update={"fusion_k": 6}) if dual else LIMITS

    def event(key, text, revision=1):
        return LiveEvent(
            **SOURCE,
            event_id=key,
            revision=revision,
            start_ms=int(key) * 10000,
            end_ms=int(key) * 10000 + 1000,
            received_at_utc=datetime.now(UTC).replace(microsecond=0),
            op="delete" if text is None else "upsert",
            text=text,
        )

    async def search(text):
        view = snapshot
        if dual:
            sparse = await asyncio.to_thread(view.lexical.search, text, top_k=6)
        response = await reader.search(
            scope, (target,), text, "dense" if dual else "hybrid", limits
        )
        if response.status not in ("ok", "empty"):
            raise RuntimeError(response.status)
        hits = [h.chunk.events[0] for h in response.items]
        if not dual:
            return [(r.event_id, r.revision) for r in hits]
        dense = [
            document(r.event_id, h.chunk.text) for r, h in zip(hits, response.items, strict=True)
        ]
        fused = reciprocal_rank_fusion([sparse, dense], k=60)
        revisions = {r.event_id: r.revision for r in hits}
        revisions.update({c.chunk_id: view.revisions[c.chunk_id] for c in sparse})
        return [(c.chunk_id, revisions[c.chunk_id]) for c in fused[:3]]

    current = {}
    log = []

    async def flush():
        nonlocal snapshot
        through = await worker.run_once(target)
        for e in log[:through]:
            if e.text:
                current[e.event_id] = e
            else:
                current.pop(e.event_id, None)
        if dual:
            docs = [document(k, e.text) for k, e in current.items()]
            snapshot = Snapshot(
                await asyncio.to_thread(BM25Retriever, docs),
                {k: e.revision for k, e in current.items()},
            )
        return through

    async def append(e):
        _, seq = await store.append(e)
        log.append(e)
        if seq != len(log):
            raise RuntimeError("write sequence mismatch")

    await append(event("1", texts["1"]))
    await flush()
    await search(texts["1"])
    start = perf_counter()
    times = {}
    reads = []
    batches = []
    visibility = []
    done = asyncio.Event()
    pending = asyncio.Event()

    async def produce():
        for i, key in enumerate(list(texts)[1:]):
            await asyncio.sleep(max(0, start + i * STEP - perf_counter()))
            await append(event(key, texts[key]))
            times[key] = perf_counter()
            pending.set()

    async def consume():
        progress = 1
        tick = start
        while progress < len(texts):
            if period:
                tick += period
                await asyncio.sleep(max(0, tick - perf_counter()))
            await pending.wait()
            pending.clear()
            before = perf_counter()
            through = await flush()
            if period == 3:
                # Model the worker's delay after processing, excluding probe time.
                tick = perf_counter()
            batches.append(
                dict(
                    backlog=through - progress,
                    through=through,
                    work_ms=round((perf_counter() - before) * 1000, 2),
                )
            )
            for e in log[progress:through]:
                hits = await search(e.text)
                visibility.append(
                    dict(
                        id=e.event_id,
                        ms=round((perf_counter() - times[e.event_id]) * 1000, 2),
                        hit=(e.event_id, e.revision) in hits,
                    )
                )
            progress = through
        done.set()

    async def read():
        while not done.is_set():
            before = perf_counter()
            hits = await search(texts["1"])
            reads.append(dict(ms=round((perf_counter() - before) * 1000, 2), hit=("1", 1) in hits))
            await asyncio.sleep(max(0, 0.1 - (perf_counter() - before)))

    async with asyncio.TaskGroup() as tasks:
        for run in (produce, consume, read):
            tasks.create_task(run())
    if await worker.backlog(target):
        raise RuntimeError("unconsumed events")
    quality = []
    for group, q, gold, *_ in data["queries"]:
        if group == "time":
            continue
        ids = [k for k, _ in await search(q)]
        quality.append(dict(query=q, ids=ids, **ranking(ids, set(gold))))

    checks = []
    for rev in (2, 3):
        for key in list(texts)[:6]:
            await append(event(key, "修订版" + texts[key] if rev == 2 else None, rev))
        await flush()
        page = await index._request("POST", "/points/scroll", {"limit": 100, "with_payload": True})
        actual = sorted(
            (p["payload"]["events"][0]["event_id"], p["payload"]["chunk_revision"])
            for p in page["points"]
        )
        expected = sorted((k, e.revision) for k, e in current.items())
        if actual != expected or (dual and sorted(snapshot.revisions.items()) != expected):
            raise RuntimeError("stale or missing point")
        for key in list(texts)[:6]:
            hits = await search("修订版" + texts[key])
            checks.append(
                dict(
                    id=key,
                    revision=rev,
                    hits=hits,
                    ok=([v for k, v in hits if k == key] == ([2] if rev == 2 else [])),
                )
            )
    seen = [x["ms"] for x in visibility if x["hit"]]
    return dict(
        visibility=distribution(seen) if seen else None,
        recent_hits=len(seen),
        within_500ms=sum(t <= 500 for t in seen),
        concurrent=distribution([x["ms"] for x in reads]),
        read_misses=sum(not x["hit"] for x in reads),
        peak_batch_backlog=max(b["backlog"] for b in batches),
        recall3=round(mean(q["recall"] for q in quality), 4),
        ndcg3=round(mean(q["ndcg"] for q in quality), 4),
        revision_pass=sum(x["ok"] for x in checks),
        batches=batches,
        probes=visibility,
        reads=reads,
        ranking=quality,
        changes=checks,
    )


async def main(args):
    data = json.loads(DATA.read_bytes())
    questions = list(data["chunks"].values()) + [q[1] for q in data["queries"]]
    questions += ["修订版" + s for s in list(data["chunks"].values())[:6]]
    result = {}
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:16433", trust_env=False, timeout=30
    ) as client:
        with (
            subprocess.Popen(
                [args.encoder_python, "-c", ENCODER, MODEL],
                text=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            ) as process,
            TemporaryDirectory() as tmp,
        ):
            encoder = Encoder(process)
            cached = CachedQueries(
                dict(zip(questions, await encoder.embed(questions), strict=True))
            )
            runs = (
                ((False, 3),) if args.poll_only else ((True, 1), (False, 0), (True, 0), (False, 1))
            )
            for dual, period in runs:
                name = ("dual" if dual else "unified") + ("_periodic" if period else "_immediate")
                if args.poll_only:
                    name = "unified_poll_3s"
                version = "stream_" + uuid4().hex
                index = QdrantIndex(
                    client, WriterEncoder(encoder), model=MODEL, index_version=version
                )
                reader = QdrantIndex(client, cached, model=MODEL, index_version=version)
                engine = create_async_engine(
                    f"sqlite+aiosqlite:///{Path(tmp).as_posix()}/{name}.db"
                )
                try:
                    async with engine.begin() as conn:
                        await conn.run_sync(metadata.create_all)
                    if dual:
                        await dense_only(index)
                    else:
                        await index.initialize(create=True)
                    reader.ready = True
                    store = SqlEventStore(engine, index_version=version)
                    report = await replay(store, index, reader, dual, period, data)
                    result[name] = report
                    print(
                        name,
                        {k: v for k, v in report.items() if not isinstance(v, list)},
                        flush=True,
                    )
                finally:
                    await engine.dispose()
                    if index.ready:
                        (await client.delete(index.path)).raise_for_status()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-python", default=sys.executable)
    parser.add_argument("--poll-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
