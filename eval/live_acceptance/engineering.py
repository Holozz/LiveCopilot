"""Local engineering controls: channel scheduling, time filtering and sealed cache."""

import argparse
import asyncio
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import httpx
from sqlalchemy.ext.asyncio import create_async_engine

from app.live.cache import CachedIndex, MemoryIndexCache
from app.live.contracts import AccessScope, LiveEvent, SearchSpec, Target
from app.live.index import QdrantIndex
from app.live.indexing import IndexConsumer
from app.live.orchestration.budget import BudgetLimits, SharedBudget
from app.live.retrieval import LiveRetrieval
from app.live.storage import SqlEventStore, metadata
from eval.live_acceptance.benchmark import ranking
from eval.live_acceptance.dynamic import WriterEncoder, distribution
from eval.live_acceptance.retrieval import DATA, ENCODER, LIMITS, MODEL, Encoder

SOURCE = dict(room_id="42", live_session_id="501", source_type="transcript")
FULL = LIMITS.model_copy(update={"fusion_k": 6})


class Observed(QdrantIndex):
    calls = 0

    async def search(self, *args):
        self.calls += 1
        result = await super().search(*args)
        if result.status not in ("ok", "empty"):
            raise RuntimeError(result.status)
        return result


def fuse(*channels):
    scores = {}
    for ids in channels:
        for rank, key in enumerate(ids):
            scores[key] = scores.get(key, 0) + 1 / (2 + rank)
    return sorted(scores, key=scores.get, reverse=True)[:3]


async def compare(modes, cases, trial, repeats):
    rows = {mode: [] for mode in modes}
    for i in range(repeats + 1):
        for j, case in enumerate(cases):
            offset = (i + j) % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                start = perf_counter()
                ids = await trial(mode, case)
                ms = round(1000 * (perf_counter() - start), 3)
                if not i:
                    continue
                rows[mode].append(
                    dict(case=j, ms=ms, ids=ids, recall=ranking(ids, set(case[2]))["recall"])
                )
    return dict(
        summary={
            k: dict(
                **distribution([r["ms"] for r in samples]),
                recall3=round(mean(r["recall"] for r in samples), 4),
            )
            for k, samples in rows.items()
        },
        cases=cases,
        rows=rows,
    )


async def evaluate(store, index, data):
    now = datetime.now(UTC).replace(microsecond=0)
    target = Target(
        **SOURCE,
        from_ms=0,
        to_ms=300000,
        started_at_utc=now - timedelta(minutes=20),
        ended_at_utc=now - timedelta(minutes=15),
    )
    scope = AccessScope(
        principal_id="17",
        authz_version="v1",
        ranges=(target,),
        expires_at_utc=now + timedelta(minutes=15),
    )
    worker = IndexConsumer(store, index, index.embedding, model=MODEL, index_version=index.version)

    def event(key, text, revision=1):
        start = int(key) * 10000
        return LiveEvent(
            **SOURCE,
            event_id=key,
            text=text,
            revision=revision,
            received_at_utc=now,
            op="delete" if text is None else "upsert",
            start_ms=start,
            end_ms=start + 1000,
        )

    events = tuple(event(k, v) for k, v in data["chunks"].items())
    await store.append_page(target, events, "18", complete=True)
    await worker.run_once(target)

    async def ids(query, mode, t=target):
        result = await index.search(scope, (t,), query, mode, LIMITS if mode == "hybrid" else FULL)
        return [hit.chunk.events[0].event_id for hit in result.items]

    async def schedule(mode, case):
        q = case[1]
        if mode == "server":
            return await ids(q, "hybrid")
        if mode == "serial":
            return fuse(await ids(q, "keyword"), await ids(q, "dense"))
        return fuse(*await asyncio.gather(ids(q, "keyword"), ids(q, "dense")))

    normal = [q for q in data["queries"] if q[0] != "time"]
    channels = await compare(["serial", "parallel", "server"], normal, schedule, 3)

    async def filter_time(mode, case):
        _, q, _, lo, hi = case
        window = target.model_copy(update={"from_ms": lo * 1000, "to_ms": hi * 1000})
        if mode == "pre":
            return await ids(q, "hybrid", window)
        # Only widen the query window within our single authorized synthetic session.
        broad = await ids(q, "hybrid")
        return [
            k
            for k in broad
            if timeline[k].start_ms < window.to_ms and timeline[k].end_ms > window.from_ms
        ]

    timeline = {e.event_id: e for e in events}
    windows = [q for q in data["queries"] if q[0] == "time"]
    clean = await compare(["pre", "post"], windows, filter_time, 3)
    # Two independent sets of verbatim repeats occur after all requested intervals.
    for n, query in enumerate((windows[0][1], windows[1][1])):
        for j in range(5):
            key = str(19 + n * 5 + j)
            timeline[key] = event(key, query)
            await store.append(timeline[key])
    await worker.run_once(target)
    noisy = await compare(["pre", "post"], windows, filter_time, 3)

    def cached():
        return CachedIndex(
            index,
            store,
            MemoryIndexCache(),
            cache_version="native-bm25-rrf2-event384-v1",
            index_version=index.version,
            version_for_target=store.candidate_version,
        )

    async def read(adapter, q, t=target, auth=scope):
        before = index.calls
        start = perf_counter()
        page = await LiveRetrieval(store, adapter).search(
            auth,
            SearchSpec(operation="hybrid", targets=(t,), query=q, limits=LIMITS),
            SharedBudget(BudgetLimits()),
        )
        if page.status not in ("ok", "partial") or not page.items or "unavailable" in page.warnings:
            raise RuntimeError((q, page.status, page.warnings))
        return dict(
            ms=round((perf_counter() - start) * 1000, 3),
            calls=index.calls - before,
            refs=[[e.event_id, e.revision] for e in page.items],
            warnings=list(page.warnings),
        )

    queries = [q[1] for q in normal[:4]]
    warm = cached()
    for q in queries:
        await read(warm, q)
    samples = {"off": [], "cold": [], "warm": []}
    modes = list(samples)
    for n in range(24):
        q = queries[n % len(queries)]
        offset = n % 3
        for mode in modes[offset:] + modes[:offset]:
            adapter = index if mode == "off" else warm if mode == "warm" else cached()
            samples[mode].append(dict(query=q, **await read(adapter, q)))
    for group in zip(*samples.values(), strict=True):
        if len({row["refs"][0][0] for row in group}) != 1:
            raise RuntimeError("first hit mismatch")
    cache = {
        name: dict(
            **distribution([r["ms"] for r in rows]), index_calls=sum(r["calls"] for r in rows)
        )
        for name, rows in samples.items()
    }
    checks = {}
    q = queries[0]

    async def check(label, calls, t=target, auth=scope):
        row = await read(warm, q, t, auth)
        if row["calls"] != calls:
            raise RuntimeError((label, row))
        checks[label] = row
        return row["refs"]

    original = await check("hit", 0)
    if ["5", 1] not in original:
        raise RuntimeError(original)
    await check("principal", 1, auth=scope.model_copy(update={"principal_id": "18"}))
    await check("grant", 1, auth=scope.model_copy(update={"authz_version": "v2"}))
    live = target.model_copy(update={"ended_at_utc": None})
    for n in range(2):
        await check(f"live{n}", 1, live, scope.model_copy(update={"ranges": (live,)}))
    await store.append(event("5", "防风毛套在户外录音时减少风噪，修订版", 2))
    for phase, calls in (("lag", 1), ("ready", 1), ("cached", 0)):
        if phase == "ready":
            await worker.run_once(target)
        refs = await check("edited_" + phase, calls)
        if ["5", 1] in refs or ["5", 2] not in refs:
            raise RuntimeError(refs)
    await store.append(event("5", None, 3))
    for phase, calls in (("lag", 1), ("ready", 1), ("cached", 0)):
        if phase == "ready":
            await worker.run_once(target)
        refs = await check("deleted_" + phase, calls)
        if any(k == "5" for k, _ in refs):
            raise RuntimeError(refs)
    return dict(
        channels=channels, clean=clean, noisy=noisy, cache=cache, samples=samples, checks=checks
    )


async def main(args):
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:16433", trust_env=False, timeout=30
    ) as client:
        with (
            subprocess.Popen(
                [args.encoder_python, "-c", ENCODER, MODEL],
                text=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            ) as proc,
            TemporaryDirectory() as tmp,
        ):
            enc = Encoder(proc)
            version = "eng_" + uuid4().hex
            index = Observed(client, WriterEncoder(enc), model=MODEL, index_version=version)
            engine = create_async_engine(f"sqlite+aiosqlite:///{Path(tmp).as_posix()}/test.db")
            try:
                async with engine.begin() as conn:
                    await conn.run_sync(metadata.create_all)
                await index.initialize(create=True)
                raw = DATA.read_bytes()
                report = await evaluate(
                    SqlEventStore(engine, index_version=version), index, json.loads(raw)
                )
                report.update(
                    dataset_sha256=sha256(raw).hexdigest(),
                    model=MODEL,
                    torch_and_st=enc.versions,
                    qdrant=(await client.get("/")).raise_for_status().json()["version"],
                )
            finally:
                await engine.dispose()
                if index.ready:
                    (await client.delete(index.path)).raise_for_status()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    for k in ("channels", "clean", "noisy"):
        print(k, report[k]["summary"])
    print(report["cache"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-python", default=sys.executable)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
