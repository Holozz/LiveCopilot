"""Offline, paired LiveService replay. One JSONL header followed by timed requests."""

import argparse
import asyncio
import json
import platform
import subprocess
from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from math import ceil, log2
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from sqlalchemy.ext.asyncio import create_async_engine

from app.core.security import mask_pii
from app.infra.rate_limit import InMemoryRateLimiter
from app.live.analysis import AnalysisHandler
from app.live.context import LiveContextProvider
from app.live.context.memory import MAX_TURNS
from app.live.contracts import AccessScope, Analysis, Draft, LiveEvent, LiveRequest, Target
from app.live.drafts import DraftHandler, _normalized
from app.live.orchestration import LiveGraph
from app.live.qa import QuestionHandler
from app.live.retrieval import LiveRetrieval
from app.live.runtime.service import LiveService
from app.live.storage import SqlEventStore, metadata
from app.providers.base import LLMResponse
from app.providers.fake import OfflineLLMProvider

START = datetime(2026, 12, 1, tzinfo=UTC)
K = 3


class Window:
    def __init__(self):
        self.rows = defaultdict(lambda: deque(maxlen=MAX_TURNS))

    async def recent(self, key):
        return tuple(self.rows[key])

    async def append(self, turn):
        self.rows[turn.key].append(turn)


class DraftFixture:
    """Deterministic provider to test transport of material, never judge style."""

    def __init__(self, theme):
        self.theme = theme
        self.calls = []

    async def generate(self, messages, **kwargs):
        payload = json.loads(messages[-1]["content"])
        self.calls.append(
            {
                "source": payload["source"],
                "claims": payload.get("claims", []),
                "input_bytes": sum(len(m["content"].encode()) for m in messages),
            }
        )
        topic = self.theme
        texts = (
            [f"{topic} 今天连工牌都跑飞了。"]
            if payload["source"]
            else [f"{topic} 今天状态真好。", f"{topic} 准备来上班了。"]
        )
        return LLMResponse(json.dumps({"candidates": texts}, ensure_ascii=False))


class Observed(LiveRetrieval):
    async def search(self, scope, spec, budget):
        start = perf_counter()
        page = await super().search(scope, spec, budget)
        self.calls.append(
            {
                "request": spec.model_dump(mode="json", exclude_none=True),
                "ids": [item.event_id for item in page.items],
                "status": page.status,
                "ms": round((perf_counter() - start) * 1000, 3),
            }
        )
        return page


def ranking(ids, gold, k=K):
    if not gold:
        raise ValueError("ranking requires positive labels")
    top = list(dict.fromkeys(ids))[:k]
    hits = len(set(top) & gold)
    dcg = sum(1 / log2(i + 2) for i, key in enumerate(top) if key in gold)
    ideal = sum(1 / log2(i + 2) for i in range(min(len(gold), k)))
    return {"recall": hits / len(gold), "precision": hits / k, "ndcg": dcg / ideal}


def event(row):
    start, received, key, source, text, *revision = row
    return LiveEvent(
        room_id="42",
        live_session_id="501",
        source_type=source,
        event_id=key,
        revision=revision[0] if revision else 1,
        text=text,
        op="delete" if text is None else "upsert",
        start_ms=start * 1000,
        end_ms=start * 1000 + 1,
        received_at_utc=START + timedelta(seconds=received),
    )


def valid_ref(ref, current, case):
    row = current.get(ref.event_id)
    return bool(
        row
        and row.op == "upsert"
        and row.room_id == case.get("room", "42")
        and (not case["sources"] or row.source_type in case["sources"])
        and row.end_ms <= case["at"] * 1000
        and all(
            getattr(row, f) == getattr(ref, f)
            for f in ("room_id", "live_session_id", "source_type", "revision", "start_ms", "end_ms")
        )
    )


def matches_source(source, original):
    return source == mask_pii(_normalized(original))


def score(case, result, current, calls, prior):
    checks = {"valid_refs": all(valid_ref(r, current, case) for r in result.citations)}
    refs = {r.event_id for r in result.citations}
    outputs = [task.typed_output for task in result.results]
    if "status" in case:
        checks["boundary"] = result.status == case["status"] and not refs and not outputs
    else:
        checks["completed"] = result.status in ("ok", "partial")
    if "gold" in case:
        gold = set(case["gold"])
        checks["evidence"] = gold == refs
        if not gold:
            checks["insufficient"] = any(
                t.error_code == "insufficient_evidence" for t in result.results
            )
    if "count" in case:
        stats = next((x for x in outputs if isinstance(x, Analysis)), None)
        checks["count"] = bool(stats and stats.message_count == case["count"])
        checks["topic"] = bool(stats and case["topic"] in stats.topics)
    if "drafts" in case:
        draft = next((x for x in outputs if isinstance(x, Draft)), None)
        checks["quantity"] = bool(draft and len(draft.candidates) == case["drafts"])
        if "source" in case:
            idx = case["source"] - 1
            checks["source"] = (
                0 <= idx < len(prior)
                and bool(calls)
                and matches_source(calls[0]["source"], prior[idx])
            )
        if case.get("gold"):
            checks["dependency"] = bool(
                calls
                and calls[0]["claims"]
                and any(
                    current[key].text in claim
                    for key in case["gold"]
                    for claim in calls[0]["claims"]
                )
            )
    return checks


async def run(path, data, memory, *, provider=None):
    header, *tasks = data
    events = deque(map(event, header["events"]))
    now = START

    def clock():
        return now

    async def grants(request):
        if request["room_id"] != "42":
            raise PermissionError
        return AccessScope(
            principal_id="17",
            authz_version="fixture",
            expires_at_utc=now + timedelta(minutes=1),
            ranges=tuple(
                Target(
                    room_id="42",
                    live_session_id="501",
                    source_type=src,
                    from_ms=0,
                    to_ms=(now - START) // timedelta(milliseconds=1),
                    started_at_utc=START,
                )
                for src in ("transcript", "danmaku")
                if not request["source_types"] or src in request["source_types"]
            ),
        )

    engine = create_async_engine(f"sqlite+aiosqlite:///{path.as_posix()}")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(metadata.create_all)
        store = SqlEventStore(engine, clock=clock)
        search = Observed(store, clock=clock)
        model = provider if provider is not None else DraftFixture(header["theme"])
        service = LiveService(
            LiveContextProvider(grants, clock=clock),
            LiveGraph(provider if provider is not None else OfflineLLMProvider()),
            {
                "qa": QuestionHandler(search, store, provider),
                "analysis": AnalysisHandler(store, read_live=True),
                "draft": DraftHandler(model, clock=clock),
            },
            InMemoryRateLimiter(limit=1000),
            store=store,
            memory=Window() if memory else None,
        )
        current = {}
        drafts = {}
        rows = []
        for case in tasks:
            now = START + timedelta(seconds=case["at"])
            while events and events[0].received_at_utc <= now:
                item = events.popleft()
                await store.append(item)
                current[item.event_id] = item
            for key in case.get("gold", []):
                if key not in current or current[key].op != "upsert":
                    raise ValueError(f"unavailable gold in {case['id']}")
            chat = case.get("chat", case["id"])
            req = LiveRequest(
                message=case["message"],
                room_id=case.get("room", "42"),
                live_session_ids=("501",),
                source_types=case["sources"],
                conversation_id=chat,
            )
            search.calls = []
            model.calls = []
            stages = []

            async def progress(node, status, trace=stages):
                trace.append([node, status, perf_counter()])

            with patch("app.live.runtime.service.utcnow", clock):
                start = perf_counter()
                result = await service.run(req, "17", case["id"], progress)
                elapsed = round((perf_counter() - start) * 1000, 3)
                for stage in stages:
                    stage[2] = round((stage[2] - start) * 1000, 3)
            draft_calls = [c for c in model.calls if "source" in c]
            checks = score(case, result, current, draft_calls, drafts.get(chat, []))
            for task in result.results:
                if isinstance(task.typed_output, Draft):
                    drafts[chat] = [c.text for c in task.typed_output.candidates]
            rank = None
            if case.get("gold") and case["group"] == "qa" and "总结" not in case["message"]:
                rank = ranking(search.calls[0]["ids"] if search.calls else [], set(case["gold"]))
            rows.append(
                {
                    "id": case["id"],
                    "group": case["group"],
                    "checks": checks,
                    "case": case,
                    "pass": all(checks.values()),
                    "rank": rank,
                    "ms": elapsed,
                    "request": req.model_dump(mode="json"),
                    "response": result.model_dump(mode="json"),
                    "stages": stages,
                    "searches": search.calls,
                    "model": model.calls,
                }
            )
        return rows
    finally:
        await engine.dispose()


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row["pass"])
    ranks = [r["rank"] for r in rows if r["rank"] is not None]
    times = sorted(t for r in rows for t in r["samples_ms"])
    hits = returned = expected = 0
    for row in rows:
        if "gold" in row["case"]:
            gold = set(row["case"]["gold"])
            ids = {ref["event_id"] for ref in row["response"]["citations"]}
            hits += len(ids & gold) if row["checks"]["valid_refs"] else 0
            expected += len(gold)
            returned += len(ids)
    return {
        "citation_counts": {"hits": hits, "returned": returned, "expected": expected},
        "invalid_reference_cases": sum(not r["checks"]["valid_refs"] for r in rows),
        "negative_with_citations": sum(
            r["group"] == "negative" and bool(r["response"]["citations"]) for r in rows
        ),
        "success": [sum(r["pass"] for r in rows), len(rows)],
        "by_group": {g: [sum(v), len(v)] for g, v in groups.items()},
        "failures": {
            r["id"]: [k for k, v in r["checks"].items() if not v] for r in rows if not r["pass"]
        },
        "rank_n": len(ranks),
        "first_page_at_3": {k: round(mean(v[k] for v in ranks), 4) for k in ranks[0]}
        if ranks
        else {},
        "p50_ms": round(median(times), 2),
        "p95_ms": round(times[ceil(0.95 * len(times)) - 1], 2),
        "tools": sum(r["response"]["usage"]["tool_calls"] for r in rows),
        "draft_fixture_calls": sum(len(r["model"]) for r in rows),
        "peak_input_bytes": max((c["input_bytes"] for r in rows for c in r["model"]), default=0),
    }


async def benchmark(path, repeats):
    raw = path.read_bytes()
    data = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    header, *cases = data
    seconds = [c["at"] for c in cases]
    received = [e[1] for e in header["events"]]
    if (
        not cases
        or len(set(c["id"] for c in cases)) != len(cases)
        or seconds != sorted(seconds)
        or received != sorted(received)
        or repeats < 1
    ):
        raise ValueError("expected unique ordered cases and arrivals, positive repeats")
    report = {
        "dataset": path.name,
        "sha256": sha256(raw).hexdigest(),
        "python": platform.python_version(),
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "profile": "SQLite / no index / offline QA / scripted drafts / local memory / sequential",
        "repeats": repeats,
        "k": K,
    }
    with TemporaryDirectory() as directory:
        for i in range(repeats + 1):
            for mem in (False, True) if i % 2 == 0 else (True, False):
                mode = "window" if mem else "off"
                rows = await run(Path(directory) / f"{mode}{i}.db", data, mem)
                if i == 0:
                    continue
                if i == 1:
                    report[mode] = {"rows": rows}
                    for r in rows:
                        r["samples_ms"] = [r["ms"]]
                else:
                    for first, r in zip(report[mode]["rows"], rows, strict=True):
                        if any(first[k] != r[k] for k in ("checks", "rank", "model")) or any(
                            first["response"][k] != r["response"][k]
                            for k in ("answer", "citations", "status", "results")
                        ):
                            raise RuntimeError(f"unstable outcome: {r['id']}")
                        first["samples_ms"].append(r["ms"])
    for mode in ("off", "window"):
        report[mode]["summary"] = aggregate(report[mode]["rows"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(benchmark(Path(__file__).with_name(args.split + ".jsonl"), args.repeats))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    for mode in ("off", "window"):
        print(mode, json.dumps(result[mode]["summary"], ensure_ascii=False))
