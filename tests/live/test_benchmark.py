from math import log2
from pathlib import Path

import pytest

from eval.live_acceptance.benchmark import benchmark, ranking


def test_rank_deduplicates_and_penalizes_missing_slots():
    result = ranking(["wrong", "b", "b"], {"a", "b"})
    assert result["precision"] == pytest.approx(1 / 3)
    assert result["recall"] == 0.5
    assert result["ndcg"] == pytest.approx((1 / log2(3)) / (1 + 1 / log2(3)))
    with pytest.raises(ValueError):
        ranking([], set())


async def test_dev_replay_boundaries_and_memory_ablation():
    dev = Path(__file__).parents[2] / "eval/live_acceptance/dev.jsonl"
    report = await benchmark(dev, 1)
    for mode in ("off", "window"):
        rows = {r["id"]: r for r in report[mode]["rows"]}
        assert report[mode]["summary"]["invalid_reference_cases"] == 0
        for key in ("future", "pre_late", "deleted", "old"):
            assert not rows[key]["response"]["citations"]
            if rows[key]["response"]["status"] == "unavailable":
                assert not rows[key]["pass"]
        for key in ("late", "revision", "foreign", "stale", "isolated"):
            assert rows[key]["pass"]
        for key in ("why", "rewrite", "mixed", "topic_follow"):
            assert rows[key]["pass"] == (mode == "window")
