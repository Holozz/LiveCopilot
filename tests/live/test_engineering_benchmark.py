import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

from eval.live_acceptance.dynamic import distribution
from eval.live_acceptance.engineering import DATA, fuse


def test_local_rrf_rewards_overlap_and_limits_pool():
    assert fuse(["a", "b", "c"], ["d", "b", "e"]) == ["b", "a", "d"]
    assert fuse([], ["z"]) == ["z"]


def test_recorded_engineering_metrics_match_trials():
    path = Path(__file__).parents[2] / "docs/live-acceptance/engineering-results.json"
    report = json.loads(path.read_bytes())
    assert report["dataset_sha256"] == sha256(DATA.read_bytes()).hexdigest()
    for name in ("channels", "clean", "noisy"):
        block = report[name]
        for mode, rows in block["rows"].items():
            assert sorted(r["case"] for r in rows) == sorted(list(range(len(block["cases"]))) * 3)
            for row in rows:
                gold = set(block["cases"][row["case"]][2])
                assert len(row["ids"]) <= 3
                assert row["recall"] == len(gold.intersection(row["ids"])) / len(gold)
            assert block["summary"][mode] == dict(
                **distribution([r["ms"] for r in rows]),
                recall3=round(mean(r["recall"] for r in rows), 4),
            )
    for mode, rows in report["samples"].items():
        assert report["cache"][mode] == dict(
            **distribution([r["ms"] for r in rows]), index_calls=sum(r["calls"] for r in rows)
        )
    samples = report["samples"]
    for off, cold, warm in zip(samples["off"], samples["cold"], samples["warm"], strict=True):
        assert off["query"] == cold["query"] == warm["query"]
        assert off["refs"] == cold["refs"] == warm["refs"]
        assert (off["calls"], cold["calls"], warm["calls"]) == (1, 1, 0)
    checks = report["checks"]
    for stage in ("lag", "ready", "cached"):
        edited = checks["edited_" + stage]["refs"]
        assert ["5", 2] in edited and ["5", 1] not in edited
        assert all(k != "5" for k, _ in checks["deleted_" + stage]["refs"])
    for key in ("principal", "grant", "live0", "live1"):
        assert checks[key]["calls"] == 1
