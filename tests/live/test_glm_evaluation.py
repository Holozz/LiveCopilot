import json
from pathlib import Path

from app.providers.base import LLMResponse
from eval.live_acceptance.benchmark import matches_source
from eval.live_acceptance.glm_planning import evaluate


def test_rewrite_material_matches_sent_form_only():
    assert matches_source("相机,好用!", "相机，好用！")
    assert not matches_source("镜头,好用!", "相机，好用！")


async def test_replay_uses_same_proposal_and_template_fallback(tmp_path):
    class InvalidPlanner:
        calls = 0

        async def generate(self, messages, **kwargs):
            self.calls += 1
            return LLMResponse("not json")

    provider = InvalidPlanner()
    path = tmp_path / "sample.jsonl"
    item = dict(
        id="x",
        group="routine",
        message="统计话题，写一条弹幕",
        tasks=["analysis", "draft"],
        fields=["a.window", "a.topics"],
        count=1,
    )
    path.write_text(json.dumps(item) + "\n" + json.dumps({**item, "id": "y"}), encoding="utf8")
    report = await evaluate(provider, path)
    assert report["requests"] == provider.calls == 1
    for row in report["rows"]:
        assert row["template"]["passed"] and row["glm"]["passed"]
        assert not row["once"]["passed"]
        assert row["glm"]["trace"].count(["replan", "started"]) == 1


def test_recorded_glm_context_results():
    data = json.loads(
        (Path(__file__).parents[2] / "docs/live-acceptance/glm-context.json").read_bytes()
    )
    for groups in data["conversations"].values():
        assert [r["id"] for r in groups["window"]] == [r["id"] for r in groups["off"]]
        for rows in groups.values():
            for row in rows:
                assert row["pass"] == all(row["checks"].values())
                for call in row["model"]:
                    usage = call["usage"]
                    assert (
                        usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"]
                    )
    assert {(r["size"], r["mode"]) for r in data["drafts"]} == {
        (n, m) for n in (12, 120, 960) for m in ("all", "tail", "projected")
    }
