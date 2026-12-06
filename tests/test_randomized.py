"""随机化组合测试：大量拆分/迟到/重启/迁移组合，逐页对照快照。"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from shardpage.harness import build_records, run_plain

KEYS = list("abcdefghij")


def _gen_plan(rng, npages, nshards, shuffle_keys=True):
    splits, late, restart = [], [], []
    for p in range(1, npages + 1):
        if rng.random() < 0.25:
            splits.append((p, f"s{rng.randrange(nshards)}",
                           rng.choice(KEYS)))
        if rng.random() < 0.30:
            late.append((p, f"s{rng.randrange(nshards)}",
                         rng.choice(["old", "new"])))
        if rng.random() < 0.20:
            restart.append(p)
    return splits, late, restart


@pytest.mark.parametrize("seed", range(40))
def test_randomized_combinations_match_snapshot(seed):
    rng = random.Random(seed)
    n = rng.randint(50, 400)
    nshards = rng.randint(2, 6)
    per_page = rng.choice([1, 2, 3, 5, 8, 13, 25])
    recs = build_records(n, KEYS, seed=seed)
    # 估算页数，用来生成事件计划
    npages = n // per_page + 5
    splits, late, restart = _gen_plan(rng, npages, nshards)
    r = run_plain(recs, nshards, per_page,
                  splits_at=splits, late_at=late, restart_at=restart,
                  migrate_after_split=rng.random() < 0.5, seed=seed)
    f = r["final"]
    assert f["exact_sequence"], (seed, f)
    assert f["duplicates"] == 0, (seed, f)
    assert f["missing"] == [], (seed, f)
    assert f["extra"] == [], (seed, f)
    for p in r["pages"]:
        assert p["order_ok"], (seed, p)
        assert p["dup_so_far"] == 0, (seed, p)
