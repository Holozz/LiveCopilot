"""Fault-injection replay for LiveGraph. No model quality or token claims."""

import argparse
import asyncio
import json
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from app.live.contracts import LiveRequest, TaskResult
from app.live.orchestration import LiveGraph
from app.providers.base import LLMResponse
from app.providers.fake import OfflineLLMProvider
from tests.live.shared.fakes import CONTEXT, fake_handler

DATA = Path(__file__).with_suffix(".jsonl")
MODES = ("template", "once", "repair")


class Planner:
    def __init__(self):
        self.case = {}
        self.sizes = []

    async def generate(self, messages, **kwargs):
        self.sizes.append(sum(len(m["content"].encode()) for m in messages))
        proposal = self.case.get("proposal", {})
        if proposal == "timeout":
            raise TimeoutError
        if proposal == "invalid":
            return LLMResponse("not json")
        if self.case.get("extra_sentiment"):
            deps = {
                "a": [],
                "d": [dict(task_id="a", field=f) for f in ("window", "topics", "sentiment")],
            }
            if self.case.get("parallel_qa"):
                deps["q"] = []
            proposal = {"dependencies": deps}
        return LLMResponse(json.dumps(proposal))


async def trial(case, graph, planner):
    planner.case = case
    planner.sizes = []
    calls = []
    fields = []
    trace = []
    fault = case.get("fault")

    async def progress(node, status):
        trace.append([node, status])

    async def handle(task, ctx, inputs, budget):
        calls.append(task.capability)
        if task.capability == "qa" and fault == "qa_down":
            return TaskResult(
                task_id=task.task_id,
                capability="qa",
                status="unavailable",
                error_code="unavailable",
            )
        if task.capability == "draft":
            for item in inputs:
                fields.extend(
                    f"{item.task_id}.{k}"
                    for k in ("window", "topics", "claims", "sentiment")
                    if getattr(item, k)
                )
        result = await fake_handler(task, ctx, inputs, budget)
        if task.capability == "analysis" and fault in ("no_sentiment", "no_topics"):
            update = {"sentiment": None} if fault == "no_sentiment" else {"topics": ()}
            result = result.model_copy(
                update={"typed_output": result.typed_output.model_copy(update=update)}
            )
        return result

    req = LiveRequest(message=case["message"])
    handlers = {k: handle for k in ("analysis", "qa", "draft")}
    start = perf_counter()
    result = await graph.run(CONTEXT, req, handlers, progress)
    ms = round((perf_counter() - start) * 1000, 3)
    statuses = {r.capability: r.status for r in result.results}
    tasks = sorted(r.capability for r in result.results)
    draft = next((r.typed_output for r in result.results if r.capability == "draft"), None)
    count = len(draft.candidates) if draft else 0
    checks = dict(
        tasks=tasks == sorted(case["tasks"]),
        once=len(calls) == len(set(calls)),
        inputs=sorted(fields) == sorted(case.get("fields", [])),
        count=count == case.get("count", 0),
    )
    if case.get("blocked"):
        upstream = "qa" if fault == "qa_down" else "analysis"
        checks["blocked"] = (
            "draft" not in calls
            and statuses.get("draft") == "skipped"
            and statuses.get(upstream) == ("unavailable" if fault == "qa_down" else "ok")
            and any(
                r.capability == "draft" and r.error_code == "dependency_failed"
                for r in result.results
            )
        )
    else:
        checks["complete"] = result.status == "ok" and sorted(calls) == sorted(case["tasks"])
    if result.usage.model_calls != len(planner.sizes):
        raise RuntimeError("planner accounting mismatch")
    return dict(
        id=case["id"],
        group=case["group"],
        passed=all(checks.values()),
        failed=[k for k, v in checks.items() if not v],
        status=result.status,
        statuses=statuses,
        calls=calls,
        inputs=fields,
        count=count,
        trace=trace,
        planner_bytes=planner.sizes,
    ), ms


async def benchmark(repeats):
    raw = DATA.read_bytes()
    cases = [json.loads(line) for line in raw.splitlines()]
    if repeats < 1 or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("positive repeats and distinct case ids required")
    planner = Planner()
    graphs = {
        "template": LiveGraph(OfflineLLMProvider()),
        "once": LiveGraph(planner, allow_repair=False),
        "repair": LiveGraph(planner),
    }
    rows = {m: {} for m in MODES}
    for i in range(repeats + 1):
        offset = i % len(MODES)
        for mode in MODES[offset:] + MODES[:offset]:
            for case in cases:
                row, ms = await trial(case, graphs[mode], planner)
                if not i:
                    continue
                saved = rows[mode].setdefault(row["id"], dict(outcome=row, ms=[]))
                if row != saved["outcome"]:
                    raise RuntimeError(f"unstable outcome {mode} {row['id']}")
                saved["ms"].append(ms)
    summary = {}
    for mode, by_id in rows.items():
        items = [v["outcome"] for v in by_id.values()]
        times = sorted(t for v in by_id.values() for t in v["ms"])
        groups = {}
        for group in sorted({c["group"] for c in cases}):
            subset = [r for r in items if r["group"] == group]
            groups[group] = [sum(r["passed"] for r in subset), len(subset)]
        summary[mode] = dict(
            by_group=groups,
            planner_calls=sum(len(r["planner_bytes"]) for r in items),
            planner_input_bytes=sum(sum(r["planner_bytes"]) for r in items),
            handler_calls=sum(len(r["calls"]) for r in items),
            p50_ms=round(median(times), 3),
            p95_ms=times[ceil(0.95 * len(times)) - 1],
        )
    recovered = [
        key
        for key in rows["once"]
        if not rows["once"][key]["outcome"]["passed"] and rows["repair"][key]["outcome"]["passed"]
    ]
    return dict(
        sha256=sha256(raw).hexdigest(),
        repeats=repeats,
        summary=summary,
        recovered=recovered,
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    report = asyncio.run(benchmark(args.repeats))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(report["summary"], report["recovered"])
