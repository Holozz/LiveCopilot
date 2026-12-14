"""Live GLM task planning, paired with a replay of the same proposal without repairs."""

import argparse
import asyncio
import json
from pathlib import Path

from app.config.settings import Settings
from app.live.orchestration import LiveGraph
from app.providers.deepseek import GLMProvider
from app.providers.fake import OfflineLLMProvider
from eval.live_acceptance.glm_replay import Meter
from eval.live_acceptance.orchestration import DATA, trial


class PairedPlanner(Meter):
    def __init__(self, provider):
        super().__init__(provider)
        self.recorded = {}

    async def generate(self, messages, **kwargs):
        self.sizes.append(sum(len(m["content"].encode()) for m in messages))
        key = json.dumps([messages, kwargs], sort_keys=True)
        if key not in self.recorded:
            self.recorded[key] = await super().generate(messages, **kwargs)
        return self.recorded[key]


def cases(data=DATA):
    for case in map(json.loads, data.read_bytes().splitlines()):
        if case["group"] == "plan_error" or case["id"] == "missed":
            continue
        yield {
            k: v for k, v in case.items() if k not in ("proposal", "extra_sentiment", "parallel_qa")
        }


async def evaluate(provider, data=DATA):
    planner = PairedPlanner(provider)
    graphs = {
        "template": LiveGraph(OfflineLLMProvider()),
        "glm": LiveGraph(planner),
        "once": LiveGraph(planner, allow_repair=False),
    }
    rows = []
    for case in cases(data):
        row = {"case": case}
        for mode, graph in graphs.items():
            before = len(planner.calls)
            result, ms = await trial(case, graph, planner)
            if any("error" in call for call in planner.calls[before:]):
                raise RuntimeError("GLM transport failed; not counted as a planning error")
            if mode == "once" and before != len(planner.calls):
                raise RuntimeError("unpaired proposal")
            row[mode] = result
            row[mode]["ms"] = ms
            if mode == "glm":
                row["new_calls"] = planner.calls[before:]
        rows.append(row)
        print(case["id"], *[row[k]["passed"] for k in graphs], flush=True)
    return dict(
        rows=rows,
        requests=len(planner.calls),
        tokens=sum(c["usage"]["total_tokens"] for c in planner.calls),
    )


async def main(out, check):
    settings = Settings(llm_max_retries=1)
    if settings.llm_provider != "glm" or not settings.llm_configured:
        raise RuntimeError("configure GLM before running")
    provider = GLMProvider(settings)
    try:
        result = await evaluate(provider, DATA.with_name("planning-check.jsonl") if check else DATA)
        result["model"] = settings.glm_model
        out.parent.mkdir(exist_ok=True, parents=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    finally:
        await provider.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Run the separate wording check")
    args = parser.parse_args()
    asyncio.run(main(args.out, args.check))
