"""Measure window reuse and draft prompt sizes on deterministic local data."""

import argparse
import asyncio
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from sqlalchemy import event
from sqlalchemy.ext.asyncio import create_async_engine

from app.live.analysis import AnalysisHandler, WindowConsumer
from app.live.contracts import EventRef, LiveEvent, LiveRequest
from app.live.drafts import DraftHandler
from app.live.orchestration import LiveGraph
from app.live.storage import SqlEventStore, metadata
from app.providers.base import LLMResponse
from app.providers.fake import OfflineLLMProvider
from tests.live.shared.fakes import AS_OF, CONTEXT, DANMAKU, SCOPE

WINDOW = DANMAKU.model_copy(update={"from_ms": 300000, "ended_at_utc": None})
SCOPE_LIVE = SCOPE.model_copy(update={"ranges": (WINDOW,)})
REQUEST = LiveRequest(message="统计最近五分钟弹幕热词，照着话题写一条弹幕")
TOKENIZE = """
import sys,json
from tokenizers import Tokenizer
t=Tokenizer.from_file(sys.argv[1])
t.no_truncation()
t.no_padding()
print(json.dumps([len(t.encode(s,add_special_tokens=False).ids) for s in json.load(sys.stdin)]))
"""


def message(i, text=None, revision=1):
    return LiveEvent(
        room_id="42",
        live_session_id="501",
        source_type="danmaku",
        event_id=str(i),
        start_ms=301000 + i * 250,
        end_ms=301001 + i * 250,
        revision=revision,
        received_at_utc=AS_OF,
        op="delete" if text is None else "upsert",
        text=text,
    )


class InstrumentedStore(SqlEventStore):
    bypass = False

    def reset(self):
        self.stats = dict(selects=0, range_calls=0, range_rows=0, verified_rows=0, snapshots=0)

    def record(self, conn, cursor, statement, *args):
        if statement.lstrip().upper().startswith("SELECT"):
            self.stats["selects"] += 1

    async def snapshots(self, *args):
        if self.bypass:
            return ()
        rows = await super().snapshots(*args)
        self.stats["snapshots"] += len(rows)
        return rows

    async def range(self, *args):
        page = await super().range(*args)
        self.stats["range_calls"] += 1
        self.stats["range_rows"] += len(page.items)
        return page

    async def verify(self, *args):
        rows = await super().verify(*args)
        self.stats["verified_rows"] += len(rows)
        return rows


class Capture:
    def __init__(self, retry):
        self.retry = retry
        self.prompts = []

    async def generate(self, messages, **kwargs):
        self.prompts.append([m["content"] for m in messages])
        if self.retry and len(self.prompts) == 1:
            return LLMResponse('{"candidates":[""]}')
        topic = json.loads(messages[-1]["content"])["topics"][0]
        return LLMResponse(
            json.dumps({"candidates": [topic + " 这波讲得真清楚"]}, ensure_ascii=False)
        )


async def publish(store):
    store.bypass = False
    store.reset()
    progress = await store.progress("analysis", WINDOW)
    version = await store.version(WINDOW)
    batch = await store.changes("analysis", WINDOW, progress, 256)
    through = await WindowConsumer(store, SCOPE_LIVE, WINDOW).process(batch, version, progress)
    if not await store.ack("analysis", WINDOW, through, progress):
        raise RuntimeError("analysis progress changed")
    return store.stats.copy()


async def scenario(store, graph, size, phase, items):
    target = WINDOW if phase != "shift" else WINDOW.model_copy(update={"from_ms": 302000})
    visible = sorted(
        (m for m in items.values() if m.text and m.start_ms >= target.from_ms),
        key=lambda m: m.start_ms,
    )
    ctx = CONTEXT.model_copy(update={"scope": SCOPE_LIVE, "targets": (target,)})
    report = dict(size=size, phase=phase, expected=len(visible))
    for mode in ("scan", "jit"):
        store.bypass = mode == "scan"
        store.reset()
        model = Capture(phase == "retry")
        handlers = {
            "analysis": AnalysisHandler(store, read_live=True),
            "draft": DraftHandler(model, clock=lambda: AS_OF),
        }
        result = await graph.run(ctx, REQUEST, handlers)
        analysis, draft = result.results
        out = analysis.typed_output
        candidate = draft.typed_output
        expected_refs = [(m.event_id, m.revision) for m in visible[:3]]
        actual_refs = [(r.event_id, r.revision) for r in result.citations]
        ok = bool(
            result.status == "ok"
            and out
            and out.message_count == len(visible)
            and out.topics
            and out.topics[0] == "相机"
            and actual_refs == expected_refs
            and candidate
            and len(candidate.candidates) == 1
            and "相机" in candidate.candidates[0].text
        )
        report[mode] = dict(
            **store.stats,
            ok=ok,
            status=result.status,
            refs=actual_refs,
            warnings=list(result.warnings),
            calls=len(model.prompts),
        )
        if mode == "scan":
            scan_prompts = model.prompts
        elif report["scan"]["ok"] and scan_prompts != model.prompts:
            raise RuntimeError("input changed across read strategies")
    if phase in ("warm", "retry"):
        raw = [[m.event_id, m.text] for m in visible]
        report["prompts"] = {}
        for kind, records in (("all", raw), ("tail", raw[-8:]), ("projected", [])):
            prompts = []
            for system, body in model.prompts:
                if records:
                    body = json.dumps({**json.loads(body), "messages": records}, ensure_ascii=False)
                prompts.append([system, body])
            report["prompts"][kind] = prompts
        report["second_in_tail"] = raw[1] in raw[-8:]
    refs = tuple(
        EventRef(**c.model_dump(include=set(EventRef.model_fields))) for c in result.citations
    )
    return report, refs


async def probe(store, refs, saved, version, chosen, expected):
    # A shared fixed scope is valid throughout this replay. Never reuse a stale revision.
    store.reset()
    eager = ()
    if chosen:
        if (await store.version(WINDOW)).change_seq == version:
            eager = tuple(saved[i] for i in chosen)
        else:
            eager = await store.verify(SCOPE_LIVE, tuple(refs[i] for i in chosen))
    eager_stats = store.stats.copy()
    store.reset()
    jit = await store.verify(SCOPE_LIVE, tuple(refs[i] for i in chosen)) if chosen else ()
    return dict(eager_use=eager_stats, jit=store.stats.copy(), ok=eager == jit == expected)


async def replay(path, size):
    engine = create_async_engine(f"sqlite+aiosqlite:///{path.as_posix()}")
    graph = LiveGraph(OfflineLLMProvider())
    try:
        async with engine.begin() as conn:
            await conn.run_sync(metadata.create_all)
        store = InstrumentedStore(engine, clock=lambda: AS_OF)
        store.reset()
        event.listen(engine.sync_engine, "before_cursor_execute", store.record)
        items = {
            i: message(i, f"相机 {('镜头','预算','防潮')[i%3]} 第{i}条") for i in range(1, size + 1)
        }
        origin = WINDOW.model_copy(update={"from_ms": 0})
        await store.append_page(origin, tuple(items.values()), str(size), complete=True)
        rows = []
        builds = []

        async def measure(phase):
            row, refs = await scenario(store, graph, size, phase, items)
            rows.append(row)
            return refs

        await measure("cold")
        builds.append(await publish(store))
        refs = await measure("warm")
        if len(refs) != 3:
            raise RuntimeError("missing sample references")
        store.reset()
        version = (await store.version(WINDOW)).change_seq
        saved = await store.verify(SCOPE_LIVE, refs)
        if saved != tuple(items[i] for i in (1, 2, 3)):
            raise RuntimeError("wrong prefetch")
        details = {"prefetch": store.stats.copy()}
        for name, chosen in (("none", ()), ("second", (1,)), ("all", (0, 1, 2))):
            details[name] = await probe(
                store, refs, saved, version, chosen, tuple(items[i + 1] for i in chosen)
            )
        for phase in ("retry", "shift"):
            await measure(phase)
        for phase, item in (
            ("edit", message(1, "相机 更正 防抖", 2)),
            ("delete", message(2, None, 2)),
            ("late", message(0, "相机 迟到 补光")),
        ):
            items[int(item.event_id)] = item
            await store.append(item)
            if phase in ("edit", "delete"):
                chosen = (0,) if phase == "edit" else (1,)
                details[phase] = await probe(store, refs, saved, version, chosen, ())
            await measure(phase)
            builds.append(await publish(store))
        await measure("refreshed")
        return dict(size=size, builds=builds, rows=rows, details=details)
    finally:
        await engine.dispose()


def summarize(runs, python, tokenizer):
    prompts = [
        p
        for run in runs
        for row in run["rows"]
        for group in row.get("prompts", {}).values()
        for p in group
    ]
    token_counts = None
    if tokenizer:
        counts = json.loads(
            subprocess.check_output(
                [python, "-c", TOKENIZE, str(tokenizer)],
                input=json.dumps([s for p in prompts for s in p]).encode(),
            )
        )
        token_counts = iter(counts)
    for run in runs:
        for row in run["rows"]:
            for name, group in row.get("prompts", {}).items():
                sizes = [sum(len(s.encode()) for s in p) for p in group]
                summary = dict(bytes=sizes, peak_bytes=max(sizes), total_bytes=sum(sizes))
                if token_counts is not None:
                    tokens = [sum(next(token_counts) for _ in p) for p in group]
                    summary.update(tokens=tokens, peak_tokens=max(tokens), total_tokens=sum(tokens))
                row["prompts"][name] = summary


async def main(args):
    with TemporaryDirectory() as tmp:
        runs = [await replay(Path(tmp) / f"{size}.db", size) for size in (12, 120, 960, 1001)]
    summarize(runs, args.tokenizer_python, args.tokenizer)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    report = dict(
        tokenizer_sha256=sha256(args.tokenizer.read_bytes()).hexdigest()
        if args.tokenizer
        else None,
        runs=runs,
    )
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    for run in runs:
        for row in run["rows"]:
            print(
                run["size"],
                row["phase"],
                [(row[m]["ok"], row[m]["range_rows"], row[m]["calls"]) for m in ("scan", "jit")],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--tokenizer-python", default="python")
    asyncio.run(main(parser.parse_args()))
