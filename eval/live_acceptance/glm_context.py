"""Opt-in GLM replay of isolated conversations and synthetic context variants."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.config.settings import Settings
from app.providers.deepseek import GLMProvider
from eval.live_acceptance.benchmark import run
from eval.live_acceptance.context_cost import replay
from eval.live_acceptance.glm_replay import Meter


class ConversationMeter(Meter):
    async def generate(self, messages, **kwargs):
        response = await super().generate(messages, **kwargs)
        if kwargs.get("max_tokens") == 800:
            payload = json.loads(messages[-1]["content"])
            self.calls[-1].update(source=payload["source"], claims=payload.get("claims", []))
        return response


async def conversations(provider, tmp):
    output = {}
    for split, modes in (("dev", ("off", "window")), ("holdout", ("window", "off"))):
        header, *cases = map(
            json.loads, Path(__file__).with_name(split + ".jsonl").read_bytes().splitlines()
        )
        data = [header, *[c for c in cases if "chat" in c]]
        output[split] = {}
        for mode in modes:
            rows = await run(
                tmp / f"{split}-{mode}.db",
                data,
                mode == "window",
                provider=ConversationMeter(provider),
            )
            compact = []
            for r in rows:
                if any("error" in c for c in r["model"]):
                    raise RuntimeError("provider error in " + r["id"])
                compact.append(
                    {
                        **{k: r[k] for k in ("id", "group", "checks", "pass", "ms", "model")},
                        "message": r["case"]["message"],
                        "status": r["response"]["status"],
                        "answer": r["response"]["answer"],
                        "citations": [x["event_id"] for x in r["response"]["citations"]],
                    }
                )
            output[split][mode] = compact
            print(
                split,
                mode,
                [(r["id"], r["pass"]) for r in compact if r["group"] == "follow"],
                flush=True,
            )
    return output


async def payloads(provider, tmp):
    outputs = []
    for size, order in (
        (12, ("all", "tail", "projected")),
        (120, ("tail", "projected", "all")),
        (960, ("projected", "all", "tail")),
    ):
        replayed = await replay(tmp / f"draft-{size}.db", size)
        warm = next(r for r in replayed["rows"] if r["phase"] == "warm")
        for mode in order:
            system, body = warm["prompts"][mode][0]
            meter = Meter(provider)
            result = await meter.generate(
                [{"role": "system", "content": system}, {"role": "user", "content": body}],
                temperature=0.4,
                max_tokens=800,
                response_format={"type": "json_object"},
            )
            try:
                candidates = json.loads(result.content)["candidates"]
                ok = (
                    isinstance(candidates, list)
                    and len(candidates) == 1
                    and isinstance(candidates[0], str)
                    and "相机" in candidates[0]
                    and len(candidates[0]) <= 80
                )
            except (ValueError, KeyError, TypeError):
                ok = False
            outputs.append(dict(size=size, mode=mode, ok=ok, **meter.calls[0]))
            print(size, mode, ok, result.usage.prompt_tokens, flush=True)
    return outputs


async def main(out):
    settings = Settings(llm_max_retries=1)
    if settings.llm_provider != "glm" or not settings.llm_configured:
        raise RuntimeError("configure GLM before running")
    provider = GLMProvider(settings)
    try:
        with TemporaryDirectory() as tmp:
            result = dict(
                model=settings.glm_model, conversations=await conversations(provider, Path(tmp))
            )
            out.parent.mkdir(exist_ok=True, parents=True)
            out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
            result["drafts"] = await payloads(provider, Path(tmp))
            out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    finally:
        await provider.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    asyncio.run(main(parser.parse_args().out))
