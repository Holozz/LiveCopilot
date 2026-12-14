"""Paired local Qdrant evaluation. Use a disposable server on localhost only."""

import argparse
import asyncio
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from uuid import uuid4

import httpx

from app.live.contracts import AccessScope, EventRef, Limits, LiveChunk, Target
from app.live.index import QdrantIndex
from eval.live_acceptance.benchmark import ranking

DATA = Path(__file__).with_name("retrieval.json")
MODEL = "BAAI/bge-small-zh-v1.5"
MODES = ("keyword", "dense", "hybrid")
LIMITS = Limits(sparse_k=6, dense_k=6, fusion_k=3, rerank_n=3)

# Keep the model resident even when torch and the application use different interpreters.
ENCODER = """
import json, sys, torch, sentence_transformers as st
torch.set_num_threads(4)
model = st.SentenceTransformer(sys.argv[1], device="cpu", local_files_only=True)
print(json.dumps([torch.__version__, st.__version__]), flush=True)
for line in sys.stdin:
    vectors = model.encode(json.loads(line), normalize_embeddings=True, show_progress_bar=False)
    print(json.dumps(vectors.tolist()), flush=True)
"""


class Encoder:
    dim = 512

    def __init__(self, process):
        self.process = process
        self.versions = json.loads(process.stdout.readline())
        self.ms = 0

    async def embed(self, texts):
        start = perf_counter()
        self.process.stdin.write(json.dumps(texts) + "\n")
        self.process.stdin.flush()
        result = json.loads(self.process.stdout.readline())
        self.ms = (perf_counter() - start) * 1000
        return result


def chunk(key, text, room="42"):
    src = dict(room_id=room, live_session_id="501", source_type="transcript")
    start = int(key) * 10000
    return LiveChunk(
        **src,
        chunk_id=key,
        chunk_revision=1,
        text=text,
        rule_version="v1",
        start_ms=start,
        end_ms=start + 1000,
        events=(EventRef(**src, event_id=key, revision=1),),
    )


def stats(rows):
    times = sorted(r["total_ms"] for r in rows)
    return {
        "n": len(rows),
        **{
            key: round(mean(r[key] for r in rows), 4)
            for key in ("top1", "recall", "precision", "ndcg")
        },
        "p50_ms": round(median(times), 2),
        "p95_ms": round(times[ceil(0.95 * len(times)) - 1], 2),
        "encode_p50_ms": round(median(r["encode_ms"] for r in rows), 2),
        "rest_p50_ms": round(median(r["total_ms"] - r["encode_ms"] for r in rows), 2),
    }


async def evaluate(index, encoder, data):
    now = datetime.now(UTC).replace(microsecond=0)
    target = Target(
        room_id="42",
        live_session_id="501",
        source_type="transcript",
        from_ms=0,
        to_ms=200000,
        started_at_utc=now - timedelta(minutes=4),
    )
    scope = AccessScope(
        principal_id="17",
        authz_version="eval",
        ranges=(target,),
        expires_at_utc=now + timedelta(minutes=10),
    )
    chunks = [chunk(k, v) for k, v in data["chunks"].items()]
    chunks += [chunk("1", data["chunks"]["1"], "43"), chunk("19", "撤回样本火星探测器")]
    vectors = await encoder.embed([c.text for c in chunks])
    for c, vector in zip(chunks, vectors, strict=True):
        await index.upsert(c, tuple(vector), index.version)

    async def query(mode, text, window):
        encoder.ms = 0
        start = perf_counter()
        result = await index.search(scope, (window,), text, mode, LIMITS)
        total = (perf_counter() - start) * 1000
        if result.status not in ("ok", "empty"):
            raise RuntimeError((mode, text, result.status))
        if any(
            h.chunk.room_id != "42" or not window.from_ms <= h.chunk.start_ms < window.to_ms
            for h in result.items
        ):
            raise RuntimeError("scope violation")
        return [h.chunk.chunk_id for h in result.items], round(total, 3), round(encoder.ms, 3)

    probes = {}
    for phase in ("before", "after"):
        if phase == "after":
            await index.retire(chunks[-1], index.version)
        for mode in MODES:
            ids, _, _ = await query(mode, chunks[-1].text, target)
            probes[f"{phase}_{mode}"] = ids
            if ("19" in ids) != (phase == "before"):
                raise RuntimeError("retirement probe failed")

    rows = {m: [] for m in MODES}
    for i, (group, text, gold, *seconds) in enumerate(data["queries"]):
        lo, hi = seconds or (0, 200)
        window = target.model_copy(update={"from_ms": lo * 1000, "to_ms": hi * 1000})
        if not set(gold) <= {
            c.chunk_id for c in chunks[:-2] if lo * 1000 <= c.start_ms < hi * 1000
        }:
            raise ValueError(text)
        offset = i % len(MODES)
        for mode in MODES[offset:] + MODES[:offset]:
            ids, total, encode = await query(mode, text, window)
            if "19" in ids:
                raise RuntimeError("retired chunk leaked")
            rows[mode].append(
                dict(
                    group=group,
                    query=text,
                    gold=gold,
                    ids=ids,
                    total_ms=total,
                    encode_ms=encode,
                    top1=int(bool(ids) and ids[0] in gold),
                    **ranking(ids, set(gold)),
                )
            )
    groups = sorted({r["group"] for r in rows["keyword"]})
    return {
        "retirement": probes,
        "summary": {m: stats(rs) for m, rs in rows.items()},
        "by_group": {
            g: {m: stats([r for r in rs if r["group"] == g]) for m, rs in rows.items()}
            for g in groups
        },
        "rows": rows,
    }


async def run(args):
    raw = DATA.read_bytes()
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{args.port}", trust_env=False
    ) as client:
        server = (await client.get("/")).raise_for_status().json()
        with subprocess.Popen(
            [args.encoder_python, "-c", ENCODER, MODEL],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as process:
            encoder = Encoder(process)
            index = QdrantIndex(client, encoder, model=MODEL, index_version="eval_" + uuid4().hex)
            try:
                await index.initialize(create=True)
                report = await evaluate(index, encoder, json.loads(raw))
            finally:
                if index.ready:
                    (await client.delete(index.path)).raise_for_status()
    report.update(
        model=MODEL,
        torch_and_st=encoder.versions,
        qdrant=server["version"],
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        dataset_sha256=sha256(raw).hexdigest(),
        limits=LIMITS.model_dump(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(report["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-python", default=sys.executable)
    parser.add_argument("--port", type=int, default=16433)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
