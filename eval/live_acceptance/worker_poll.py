"""Real worker loop and index with a timed, local mock of StreamHub responses."""

import argparse
import asyncio
import json
import subprocess
import sys
from contextlib import suppress
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import httpx
from sqlalchemy.ext.asyncio import create_async_engine

from app.config.settings import LiveWorkerRoom, Settings
from app.core.time import utcnow
from app.live.contracts import AccessScope, Target
from app.live.index import QdrantIndex
from app.live.indexing import IndexConsumer
from app.live.runtime.streamhub import StreamHub
from app.live.runtime.worker import LiveWorker
from app.live.storage import SqlEventStore, metadata
from eval.live_acceptance.dynamic import CachedQueries, WriterEncoder, distribution
from eval.live_acceptance.retrieval import DATA, ENCODER, LIMITS, MODEL, Encoder


async def run(store, index, reader, texts, active, first):
    settings = Settings(
        live_worker_rooms=(LiveWorkerRoom(room_id="42", principal_id="17"),),
        live_worker_sessions=(),
        live_analysis_enabled=False,
        live_summaries_enabled=False,
        live_poll_seconds=3,
        live_active_poll_seconds=active,
        streamhub_live_url="http://streamhub.invalid",
        streamhub_copilot_token="scope",
        streamhub_copilot_sync_token="sync",
    )
    now = utcnow()
    now = now.replace(microsecond=now.microsecond // 1000 * 1000)
    target = Target(
        room_id="42",
        live_session_id="501",
        source_type="danmaku",
        from_ms=0,
        to_ms=60000,
        started_at_utc=now - timedelta(seconds=30),
    )
    scope = AccessScope(
        principal_id="17",
        authz_version="v1",
        ranges=(target,),
        expires_at_utc=now + timedelta(minutes=2),
    )
    times = [first + i * 0.25 for i in range(len(texts))]
    messages = [
        dict(
            room_id="42",
            live_session_id="501",
            message_id=str(i + 1),
            text=t,
            created_at_utc=(now + timedelta(seconds=times[i])).isoformat(timespec="milliseconds"),
        )
        for i, t in enumerate(texts)
    ]
    polls = []
    scopes = []

    def handle(request):
        elapsed = perf_counter() - start
        if request.url.path.endswith("/scope"):
            scopes.append(round(elapsed, 3))
            data = scope.model_dump(mode="json")
        else:
            polls.append(round(elapsed, 3))
            after = int(request.url.params["afterId"])
            items = [
                m
                for m, t in zip(messages, times, strict=True)
                if t <= elapsed and int(m["message_id"]) > after
            ]
            data = dict(
                items=items,
                next_after_id=items[-1]["message_id"] if items else str(after),
                has_more=False,
                coverage="partial",
            )
        return httpx.Response(200, json=dict(success=True, data=data))

    commits = asyncio.Queue()

    class Observed(IndexConsumer):
        async def process(self, changes, version, progress):
            through = await super().process(changes, version, progress)
            commits.put_nowait((through, perf_counter()))
            return through

    consumer = Observed(store, index, index.embedding, model=MODEL, index_version=index.version)
    probes = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        worker = LiveWorker(settings, store, StreamHub(settings, http), http, consumer)
        start = perf_counter()
        task = asyncio.create_task(worker.run())
        try:
            async with asyncio.timeout(15):
                while len(probes) < len(texts):
                    through, ack = await commits.get()
                    for i in range(len(probes), through):
                        result = await reader.search(scope, (target,), texts[i], "hybrid", LIMITS)
                        if not any(h.chunk.events[0].event_id == str(i + 1) for h in result.items):
                            raise RuntimeError((i, result.status))
                        arrival = start + times[i]
                        probes.append(
                            dict(
                                id=i + 1,
                                ack_ms=round((ack - arrival) * 1000, 2),
                                visible_ms=round((perf_counter() - arrival) * 1000, 2),
                            )
                        )
            await asyncio.sleep(max(0, start + 8 - perf_counter()))
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
    return dict(
        visibility=distribution([p["visible_ms"] for p in probes]),
        ack=distribution([p["ack_ms"] for p in probes]),
        within_500ms=sum(p["visible_ms"] <= 500 for p in probes),
        sync_times_s=polls,
        scope_times_s=scopes,
        probes=probes,
    )


async def main(args):
    texts = list(json.loads(DATA.read_bytes())["chunks"].values())
    reports = {}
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
            queries = CachedQueries(dict(zip(texts, await enc.embed(texts), strict=True)))
            for label, first in (("busy", -0.05), ("cold", 0.1)):
                for active in (None, 0.25) if label == "busy" else (0.25, None):
                    name = label + ("_fixed" if active is None else "_active")
                    version = "worker_" + uuid4().hex
                    engine = create_async_engine(
                        f"sqlite+aiosqlite:///{Path(tmp).as_posix()}/{name}.db"
                    )
                    index = QdrantIndex(
                        client, WriterEncoder(enc), model=MODEL, index_version=version
                    )
                    reader = QdrantIndex(client, queries, model=MODEL, index_version=version)
                    try:
                        async with engine.begin() as conn:
                            await conn.run_sync(metadata.create_all)
                        await index.initialize(create=True)
                        await reader.initialize()
                        store = SqlEventStore(engine, index_version=version)
                        r = await run(store, index, reader, texts, active, first)
                        reports[name] = r
                        print(
                            name, r["visibility"], r["within_500ms"], r["sync_times_s"], flush=True
                        )
                    finally:
                        await engine.dispose()
                        if index.ready:
                            (await client.delete(index.path)).raise_for_status()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-python", default=sys.executable)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
