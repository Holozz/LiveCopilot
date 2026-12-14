from eval.live_acceptance.context_cost import replay, summarize


async def test_snapshot_reads_and_draft_projection(tmp_path):
    run = await replay(tmp_path / "window.db", 12)
    rows = {row["phase"]: row for row in run["rows"]}
    assert all(row["jit"]["ok"] and row["scan"]["ok"] for row in run["rows"])
    assert rows["warm"]["jit"]["range_rows"] == 0
    assert rows["warm"]["jit"]["verified_rows"] == 3
    assert rows["warm"]["scan"]["range_rows"] == 12
    assert rows["shift"]["jit"]["range_rows"] == 9
    for phase in ("edit", "delete", "late"):
        assert rows[phase]["jit"]["range_rows"] == rows[phase]["expected"]
    for phase in ("none", "second", "all", "edit", "delete"):
        assert run["details"][phase]["ok"]
    assert run["details"]["second"]["jit"]["verified_rows"] == 1
    assert run["details"]["none"]["jit"]["selects"] == 0
    assert not rows["warm"]["second_in_tail"]
    summarize([run], None, None)
    calls = rows["retry"]["prompts"]
    assert len(calls["projected"]["bytes"]) == 2
    assert calls["projected"]["peak_bytes"] < calls["projected"]["total_bytes"]
    assert (
        calls["projected"]["total_bytes"]
        < calls["tail"]["total_bytes"]
        < calls["all"]["total_bytes"]
    )


async def test_bounded_live_scan_never_drafts_from_incomplete_window(tmp_path):
    run = await replay(tmp_path / "large.db", 1001)
    rows = {row["phase"]: row for row in run["rows"]}
    for phase in ("cold", "edit", "late"):
        actual = rows[phase]["jit"]
        assert not actual["ok"]
        assert actual["calls"] == 0
        assert "partial_coverage" in actual["warnings"]
    assert rows["delete"]["jit"]["ok"]
    assert rows["refreshed"]["jit"]["ok"]
    assert rows["refreshed"]["jit"]["range_rows"] == 0
