"""Opt-in network replay. Send only fixed, synthetic fixtures to GLM."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from sqlalchemy.ext.asyncio import create_async_engine

from app.config.settings import Settings
from app.live.contracts import LiveRequest
from app.live.drafts import DraftHandler
from app.live.orchestration import LiveGraph
from app.live.storage import SqlEventStore, metadata
from app.providers.deepseek import GLMProvider
from eval.live_acceptance.question_replay import BOTH, CASES, EVENTS, NOW, WITHDRAWN, run_case
from tests.live.shared.fakes import CONTEXT, fake_handler


class Meter:
    def __init__(self, provider):
        self.provider = provider
        self.calls = []

    async def generate(self, messages, **kwargs):
        start = perf_counter()
        record = {"max_tokens": kwargs.get("max_tokens")}
        self.calls.append(record)
        try:
            response = await self.provider.generate(messages, **kwargs)
            record.update(usage=response.usage.model_dump(), content=response.content)
            return response
        except BaseException as exc:
            record["error"] = type(exc).__name__
            raise
        finally:
            record["ms"] = round((perf_counter() - start) * 1000, 2)


async def run(store, provider):
    for t in BOTH:
        rows = tuple(e for e in EVENTS if e.source_type == t.source_type)
        await store.append_page(t, rows, rows[-1].event_id, complete=True)
    await store.append(WITHDRAWN.model_copy(update={"revision": 2, "op": "delete", "text": None}))
    results = []
    for case in CASES:
        meter = Meter(provider)
        baseline = await run_case(store, case, False)
        row = await run_case(store, case, False, provider=meter)
        row["planner_calls"] = sum(c["max_tokens"] == 160 for c in meter.calls)
        row.update(question=case.question, calls=meter.calls, baseline_exact=baseline["exact"])
        results.append(row)
        print(case.name, row["exact"], len(meter.calls), flush=True)
        if meter.calls and all("error" in c for c in meter.calls):
            raise RuntimeError("provider unavailable; check endpoint, key or quota")
    meter = Meter(provider)
    graph = LiveGraph(meter)
    req = LiveRequest(message="分析弹幕热词，按热词写两条弹幕")
    result = await graph.run(
        CONTEXT,
        req,
        {"analysis": fake_handler, "draft": DraftHandler(meter, clock=lambda: CONTEXT.as_of)},
    )
    stream = "".join(
        [
            part
            async for part in provider.stream(
                [{"role": "user", "content": "请只回复：直播测试成功"}], max_tokens=40
            )
        ]
    )
    calls = [c for r in results for c in r["calls"]]
    return dict(
        qa=results,
        qa_calls=len(calls),
        qa_tokens=sum(c.get("usage", {}).get("total_tokens", 0) for c in calls),
        graph=dict(status=result.status, answer=result.answer, calls=meter.calls),
        stream=stream,
    )


async def main(out):
    settings = Settings(llm_max_retries=1)
    if settings.llm_provider != "glm" or not settings.llm_configured:
        raise RuntimeError("configure LLM_PROVIDER=glm and GLM_API_KEY")
    provider = GLMProvider(settings)
    with TemporaryDirectory() as tmp:
        engine = create_async_engine(f"sqlite+aiosqlite:///{Path(tmp).as_posix()}/qa.db")
        try:
            async with engine.begin() as conn:
                await conn.run_sync(metadata.create_all)
            report = await run(SqlEventStore(engine, clock=lambda: NOW), provider)
            report["model"] = settings.glm_model
            out.parent.mkdir(exist_ok=True, parents=True)
            out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        finally:
            await engine.dispose()
            await provider.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(main(parser.parse_args().out))
