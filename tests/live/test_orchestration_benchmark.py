from eval.live_acceptance.orchestration import benchmark


async def test_repair_preserves_required_dependencies_and_never_retries_the_planner():
    report = await benchmark(1)
    rows = report["rows"]
    for key in (
        "invalid_json",
        "invalid_scope",
        "drop_required",
        "timeout",
        "optional",
        "optional_parallel",
    ):
        before = rows["once"][key]["outcome"]
        after = rows["repair"][key]["outcome"]
        assert not before["passed"] and after["passed"]
        assert len(before["planner_bytes"]) == len(after["planner_bytes"]) == 1
        assert before["planner_bytes"] == after["planner_bytes"]
        assert ["replan", "started"] not in before["trace"]
        assert after["trace"].count(["replan", "started"]) == 1
        assert len(after["calls"]) == len(set(after["calls"]))
    for mode in rows.values():
        for key in ("required", "missing_topics", "qa_down"):
            assert mode[key]["outcome"]["passed"]
            assert "draft" not in mode[key]["outcome"]["calls"]
        for key in ("qa", "topics", "copy"):
            assert mode[key]["outcome"]["planner_bytes"] == []


async def test_one_shot_never_executes_bad_plans_and_ok_does_not_imply_completion():
    report = await benchmark(1)
    for key in ("invalid_json", "invalid_scope", "drop_required", "timeout"):
        assert report["rows"]["once"][key]["outcome"]["calls"] == []
    for key in ("missed", "unasked"):
        row = report["rows"]["repair"][key]["outcome"]
        assert row["status"] == "ok"
        assert "tasks" in row["failed"]
        assert not row["passed"]
