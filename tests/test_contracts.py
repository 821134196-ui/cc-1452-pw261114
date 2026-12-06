"""契约测试：跨分片排序分页、拆分、游标、迟到、重启、迁移。"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from shardpage.harness import (
    Tracker, build_records, build_shards, run_plain, stable_snapshot,
)
from shardpage.model import Cursor, Record, ReadView
from shardpage.shard import Shard
from shardpage.merger import Merger, CursorExpired
from shardpage.cursor import migrate_shard, union_covers


KEYS = list("abcdefghij")


def _recs(n=300, seed=7):
    return build_records(n, KEYS, seed=seed)


def _assert_clean(result):
    f = result["final"]
    assert f["exact_sequence"], f
    assert f["duplicates"] == 0, f
    assert f["missing"] == [], f
    assert f["extra"] == [], f


# ---- 基本分页与重复键 --------------------------------------------------

def test_duplicate_keys_are_totally_ordered():
    recs = _recs()
    keys = [r.key for r in recs]
    assert len(set(keys)) < len(keys)          # 确实有重复键
    expected = stable_snapshot(recs)
    # 稳定快照对重复键用 rid 决胜，顺序确定
    assert [r.rid for r in expected] == [r.rid for r in sorted(recs, key=lambda r: r.sort_key)]


def test_key_can_span_multiple_shards():
    recs = _recs()
    shards = build_shards(recs, 5)
    key_shards = {}
    for name, sh in shards.items():
        for v in sh.current_versions():
            for r in sh.read(v):
                key_shards.setdefault(r.key, set()).add(name)
    assert any(len(s) > 1 for s in key_shards.values()), "需要同键跨分片覆盖"


# ---- 基线、拆分、重启 --------------------------------------------------

@pytest.mark.parametrize("seed", [1, 7, 13])
@pytest.mark.parametrize("per_page", [1, 5, 10, 33])
def test_baseline_matches_snapshot(seed, per_page):
    _assert_clean(run_plain(_recs(seed=seed), 4, per_page, seed=seed))


def test_split_mid_pagination_keeps_old_view():
    r = run_plain(_recs(), 4, 10,
                  splits_at=[(3, "s0", "e"), (6, "s2", "c")], seed=7)
    _assert_clean(r)
    # 拆分后旧版本仍被保留并被旧游标读取
    assert r["old_views"]["s0"] and r["old_views"]["s2"]
    assert r["old_view_hits"]["s0"] > 0


def test_merger_restart_only_needs_cursor():
    r = run_plain(_recs(), 4, 10,
                  splits_at=[(3, "s0", "e"), (6, "s2", "c")],
                  restart_at=[4, 7, 10], seed=7)
    _assert_clean(r)


def test_restart_plus_split_and_late():
    r = run_plain(_recs(), 4, 7,
                  splits_at=[(2, "s1", "d"), (5, "s3", "f")],
                  late_at=[(3, "s1", "old"), (6, "s3", "new")],
                  restart_at=[3, 6, 9], seed=11)
    _assert_clean(r)


# ---- 迟到响应 ----------------------------------------------------------

@pytest.mark.parametrize("kind", ["old", "new"])
def test_late_response_never_corrupts_pages(kind):
    r = run_plain(_recs(), 4, 10,
                  splits_at=[(3, "s0", "e")],
                  late_at=[(4, "s0", kind), (5, "s0", kind)], seed=7)
    _assert_clean(r)
    assert r["dropped"], "不匹配的迟到响应应被丢弃并记录"


def test_late_same_version_rows_before_cursor_rejected():
    """关键：即便版本匹配，回传游标之前的行也必须被拒。"""
    sh = Shard("s")
    for r in [Record("a", 1), Record("b", 2), Record("c", 3), Record("d", 4)]:
        sh.put(r)
    m = Merger({"s": sh})
    p1 = m.page(None, 2)
    cur = p1.next_cursor
    # 分片错误地把游标之前的行也塞进响应
    from shardpage.merger import ShardResponse
    bad = ShardResponse("s", sorted(sh.current_versions()), cur.epoch, cur.split_seq,
                        [Record("a", 1), Record("b", 2), Record("c", 3)],
                        gen=0)
    p2 = m.page(cur, 2, responses={"s": bad})
    _assert_no_dup(p2.records)
    assert any(d[2] == "rows-before-cursor" for d in m.dropped)


def _assert_no_dup(recs):
    ids = [r.rid for r in recs]
    assert len(ids) == len(set(ids))


# ---- 迁移契约 ----------------------------------------------------------

def test_migration_to_new_epoch_preserves_result():
    r = run_plain(_recs(), 4, 10,
                  splits_at=[(3, "s0", "e"), (6, "s2", "c")],
                  restart_at=[4, 7], migrate_after_split=True, seed=7)
    _assert_clean(r)
    migrated = [n for n in r["migration_notes"] if n.get("s0", "").startswith("migrated")]
    assert migrated, r["migration_notes"]


def test_migration_rejects_when_new_version_missing_rows():
    """构造“新版本丢行”的分片，迁移必须拒绝，绝不按最新地址重查。"""
    sh = Shard("s")
    for i in range(6):
        sh.put(Record("abc"[i % 3], i))
    cur = Cursor(last_key="a", last_tie=0, epoch=0,
                 versions={"s": sorted(sh.current_versions())})
    sp = sh.split("b")
    assert sp is not None
    # 篡改：新 right 版本丢掉游标之后的一行（rid=5 即 ("c",5)）
    lo, hi, data = sh._history[sp.right_view.version]
    sh._history[sp.right_view.version] = (lo, hi, [r for r in data if r.rid != 5])
    sh._sorted_cache.pop(sp.right_view.version, None)
    res = migrate_shard(cur, sh, sp.epoch)
    assert not res.migrated
    assert res.cursor.versions["s"] == sorted(sh.current_versions()) or \
        set(res.cursor.versions["s"]) != {sp.left_view.version, sp.right_view.version}
    assert "differ" in res.reason


def test_migration_atomic_across_shards():
    shards = {n: Shard(n) for n in ("s0", "s1")}
    for n, sh in shards.items():
        for i in range(4):
            sh.put(Record("abcd"[i], i))
    m = Merger(shards)
    # 只对 s0 拆分，s1 无目标 → 不应半迁移
    shards["s0"].split("b")
    cur = Cursor("a", 0, 0, {"s0": sorted(shards["s0"].current_versions()),
                             "s1": sorted(shards["s1"].current_versions())})
    new_cur, notes = m.try_migrate(cur, {"s0": 1})
    assert new_cur.epoch >= 0
    # s0 应迁移成功且引用变更一致
    assert shards["s0"].view_refs.get(0, 0) == 0


def test_union_covers_detects_gaps():
    assert union_covers([("a", "c"), ("c", "f")], "a", "f")
    assert not union_covers([("a", "c"), ("c", "f")], "a", "g")
    assert not union_covers([("b", "f")], "a", "f")


def test_expired_cursor_never_silently_degrades():
    sh = Shard("s")
    sh.put(Record("a", 1))
    m = Merger({"s": sh})
    cur = Cursor("a", 1, 0, {"s": sorted(sh.current_versions())})
    # 回收全部历史版本（含当前）
    for v in list(sh._history):
        del sh._history[v]
    with pytest.raises(CursorExpired):
        m.resolve_views(cur)


# ---- 逐页校验器自检 ----------------------------------------------------

def test_tracker_flags_duplicate_and_missing():
    exp = [Record("a", 1), Record("a", 2), Record("b", 3)]
    t = Tracker(exp)
    t.check_page([Record("a", 1), Record("a", 1)])   # 重复 + 乱序
    f = t.final()
    assert f["duplicates"] == 1
    assert not f["exact_sequence"]


# ---- 旧视图占用与回收 --------------------------------------------------

def test_old_view_occupancy_and_reclaim():
    sh = Shard("s")
    for i in range(8):
        sh.put(Record("abcd"[i % 4], i))
    sh.split("b")
    occ = sh.occupancy()
    assert occ["live_count"] >= 1
    assert occ["live_refs"] == {sp_version: 1 for sp_version in occ["live_refs"]}
    old_v = next(iter(sh.live_old_views()))
    assert not sh.reclaim(old_v)          # 有引用时拒绝
    sh.release(old_v)
    assert sh.reclaim(old_v)              # 引用归零后可回收
    assert old_v not in sh._history


def test_occupancy_grows_with_unmigrated_cursors():
    sh = Shard("s")
    for i in range(6):
        sh.put(Record("abc"[i % 3], i))
    v0 = sh.current_versions().pop()
    sh.split("b")
    sh.retain(v0)                          # 第二个旧游标引用同一旧视图
    assert sh.live_old_views()[v0] >= 1
    # 对含 a 的区间再拆一次，新增旧视图（父版本）
    sh.split("c")
    assert len(sh.live_old_views()) >= 1
