"""场景仿真：单份稳定快照作为对照，逐页校验顺序/重漏。

仿真要素
--------
- N 条记录，键允许重复；全局唯一 ``rid`` 作为决胜字段。
- 按 ``rid`` 哈希分配到分片 → **同一键可分布在多个分片**。
- 分页过程中在任意页后拆分某分片（旧视图冻结并保留）。
- 可注入**迟到响应**（旧版/新版数据带着旧代次标签）。
- 可“重启”合并器（丢弃内存态，仅凭游标恢复）。
- 统计旧视图占用（引用数与命中数）。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .model import Cursor, Record, sort_key
from .merger import Merger, ShardResponse
from .shard import Shard


def build_records(n: int, key_alphabet: list[str], seed: int) -> list[Record]:
    rng = random.Random(seed)
    out: list[Record] = []
    seen: set[int] = set()
    for i in range(n):
        rid = rng.randrange(0, 10 * n)
        while rid in seen:
            rid = (rid + 1) % (10 * n)
        seen.add(rid)
        out.append(Record(rng.choice(key_alphabet), rid, f"p{rid}"))
    return out


def build_shards(records: list[Record], nshards: int) -> dict[str, Shard]:
    shards = {f"s{i}": Shard(f"s{i}") for i in range(nshards)}
    for rec in records:
        name = f"s{rec.rid % nshards}"
        shards[name].put(rec)
    return shards


def stable_snapshot(records: list[Record]) -> list[Record]:
    """对照：对初始记录集合做一次全序排序即稳定快照。"""
    return sorted(records, key=sort_key)


@dataclass
class Tracker:
    """逐页校验器。"""
    expected: list[Record]
    seen: list[Record] = field(default_factory=list)
    pages: int = 0

    def check_page(self, recs: list[Record]) -> dict:
        bad_order = []
        prev = self.seen[-1] if self.seen else None
        for r in recs:
            if prev is not None and r.sort_key <= prev.sort_key:
                bad_order.append((prev.sort_key, r.sort_key))
            prev = r
        self.seen.extend(recs)
        self.pages += 1
        dup = len(self.seen) - len({r.rid for r in self.seen})
        return {
            "page": self.pages,
            "n": len(recs),
            "bad_order": bad_order,
            "dup_so_far": dup,
            "missing_so_far": len(self.expected) - len({r.rid for r in self.seen}),
        }

    def final(self) -> dict:
        seen_ids = [r.rid for r in self.seen]
        expected_ids = [r.rid for r in self.expected]
        return {
            "pages": self.pages,
            "rows": len(self.seen),
            "exact_sequence": seen_ids == expected_ids,
            "first_divergence": next(
                ((i, a, b) for i, (a, b) in enumerate(zip(seen_ids, expected_ids))
                 if a != b), None),
            "duplicates": len(seen_ids) - len(set(seen_ids)),
            "missing": sorted(set(expected_ids) - set(seen_ids)),
            "extra": sorted(set(seen_ids) - set(expected_ids)),
        }


def run_plain(records: list[Record], nshards: int, per_page: int,
              splits_at: list[tuple[int, str, str]] | None = None,
              late_at: list[tuple[int, str, str]] | None = None,
              restart_at: list[int] | None = None,
              migrate_after_split: bool = False,
              seed: int = 1) -> dict:
    """跑一次分页会话，返回逐页报告 + 终态报告。

    splits_at:  [(page_no, shard, boundary)] 在该页后拆分
    late_at:    [(page_no, shard, kind)]     该页注入迟到响应
                 kind ∈ {"old", "new"}：用旧/最新版本的数据冒充响应
    restart_at: [page_no] 在该页后重启合并器
    """
    shards = build_shards(records, nshards)
    expected = stable_snapshot(records)
    tracker = Tracker(expected)
    merger = Merger(shards)

    splits_at = splits_at or []
    late_at = late_at or []
    restart_at = restart_at or []

    cursor: Cursor | None = None
    page_reports = []
    migration_notes: list[dict] = []
    all_dropped: list[tuple[str, int, str]] = []
    all_hits: dict[str, int] = {}
    page_no = 0
    rng = random.Random(seed + 99)

    while True:
        page_no += 1
        responses: dict[str, ShardResponse] = {}
        for (_p, shard_name, kind) in late_at:
            if _p != page_no:
                continue
            sh = shards[shard_name]
            after = (cursor.last_key, cursor.last_tie) if cursor else None
            assert sh is not None
            if kind == "old":
                # 迟到的更老视图：先于当前游标绑定版本的历史版本
                bound_vs = (
                    (cursor.versions.get(shard_name) or sorted(sh.current_versions()))
                    if cursor else sorted(sh.current_versions())
                )
                cands = [v for v in sh._history if v < min(bound_vs)]
                vid = max(cands) if cands else min(bound_vs)
                vids = [vid]
                resp_epoch = max(0, (cursor.epochs.get(shard_name, 0)
                                     if cursor else 0) - 1)
            else:
                # 迟到的更新分区版本（分片已拆分，游标仍绑旧版本）
                vids = sorted(sh.current_versions())
                resp_epoch = sh.epoch
            data: list[Record] = []
            for v in vids:
                lo, hi = sh.version_bounds(v)
                data.extend(sh.read(v, hi, after, lo=lo))
            data.sort(key=lambda r: r.sort_key)
            responses[shard_name] = ShardResponse(
                shard=shard_name, versions=vids, epoch=resp_epoch,
                split_seq=cursor.split_seq if cursor else 0,
                records=data, gen=0,
            )
        page = merger.page(cursor, per_page, responses=responses)
        off = len(tracker.seen)
        expected_seg = expected[off:off + len(page.records)]
        page_order_ok = [r.rid for r in page.records] == [r.rid for r in expected_seg]
        tracker.check_page(page.records)
        page_reports.append({
            "page": page_no,
            "n": len(page.records),
            "order_ok": page_order_ok,
            "dup_so_far": len(tracker.seen) - len({r.rid for r in tracker.seen}),
            "late": page.late_shards,
            "dropped": list(merger.dropped),
        })
        cursor = page.next_cursor
        if cursor is None:
            break

        for (_p, shard_name, boundary) in splits_at:
            if _p == page_no and shard_name in shards:
                shards[shard_name].split(boundary)
        for p in restart_at:
            if p == page_no:
                all_dropped.extend(merger.dropped)
                for k, v in merger.old_view_hits.items():
                    all_hits[k] = all_hits.get(k, 0) + v
                merger = Merger(shards)      # 丢掉内存态，仅凭游标
        if migrate_after_split and splits_at:
            targets = {}
            for (_p, shard_name, _b) in splits_at:
                if _p <= page_no and shard_name in shards:
                    targets[shard_name] = shards[shard_name].epoch
            if targets:
                cursor, notes = merger.try_migrate(cursor, targets)
                migration_notes.append(notes)

    final = tracker.final()
    old_views = {n: sh.live_old_views() for n, sh in shards.items()}
    all_dropped.extend(merger.dropped)
    for k, v in merger.old_view_hits.items():
        all_hits[k] = all_hits.get(k, 0) + v
    return {
        "pages": page_reports,
        "final": final,
        "old_views": old_views,
        "old_view_hits": all_hits,
        "migration_notes": migration_notes,
        "dropped": all_dropped,
    }
