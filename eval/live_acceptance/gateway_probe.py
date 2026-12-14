"""Probe a local StreamHub gateway seeded with the two Redis messages from round 11."""

import argparse
import json
import os
import time
from pathlib import Path
from uuid import uuid4

import httpx


def probe(gateway, token, chat, out):
    rows = []
    with httpx.Client(timeout=60, trust_env=False) as client:
        for label, message in [
            ("qa", "弹幕里何时提到Redis"),
            ("mixed", "分析最近三分钟弹幕话题，根据这些话题写两条弹幕"),
            ("direct", "写两条关于Redis的弹幕"),
            ("rewrite", "把第二条改得幽默一点"),
            ("fresh", "把第二条改得幽默一点"),
        ]:
            body = {
                **chat,
                "conversation_id": chat["conversation_id"]
                + ("-new" if label == "fresh" else "-glm"),
                "message": message,
            }
            start = time.monotonic()
            res = client.post(
                gateway + "/api/v1/live/chat",
                json=body,
                headers={"Authorization": "Bearer " + token},
            )
            ms = round((time.monotonic() - start) * 1000, 2)
            res.raise_for_status()
            data = res.json()
            rows.append(
                dict(
                    id=label,
                    message=message,
                    ms=ms,
                    status=data["status"],
                    answer=data["answer"],
                    refs=[r["event_id"] for r in data["citations"]],
                    tasks=[
                        {k: r.get(k) for k in ("capability", "status", "error_code", "warnings")}
                        for r in data["results"]
                    ],
                    outputs=[r["typed_output"] for r in data["results"]],
                )
            )
            print(label, ms, data["status"], flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return rows


def checks(rows):
    qa, mixed, direct, rewrite, fresh = rows
    tasks = {r["capability"]: r for r in mixed["outputs"] if r}
    analysis = tasks.get("analysis", {})
    drafts = tasks.get("draft", {}).get("candidates", [])
    direct_drafts = [c for r in direct["outputs"] if r for c in r.get("candidates", [])]
    edits = [c for r in rewrite["outputs"] if r for c in r.get("candidates", [])]
    expected = {"8101", "8102"}
    return {
        "qa_exact": set(qa["refs"]) == expected and "Redis" in qa["answer"],
        "coverage_disclosed": mixed["status"] == "partial"
        and "覆盖不完整" in mixed["answer"]
        and any(
            t["capability"] == "analysis" and "partial_coverage" in t["warnings"]
            for t in mixed["tasks"]
        ),
        "analysis": set(mixed["refs"]) == expected
        and analysis.get("message_count") == 2
        and "Redis" in analysis.get("topics", []),
        "mixed_pair": len(drafts) == 2 and all("Redis" in c["text"] for c in drafts),
        "direct_pair": len(direct_drafts) == 2 and all("Redis" in c["text"] for c in direct_drafts),
        "rewrite_one": len(edits) == 1 and "Redis" in edits[0]["text"],
        "fresh": fresh["status"] == "clarify" and not fresh["outputs"] and not fresh["refs"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = checks(
        probe(
            f"http://127.0.0.1:{args.port}",
            os.environ["STREAMHUB_PROBE_TOKEN"],
            dict(
                room_id="4200",
                live_session_ids=["5010"],
                conversation_id=uuid4().hex,
                source_types=["danmaku"],
            ),
            args.out,
        )
    )
    print(json.dumps(result))
    raise SystemExit(0 if all(result.values()) else 1)
