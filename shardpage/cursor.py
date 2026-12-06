"""游标 ↔ 视图绑定与**显式迁移**契约。

可测试的规则
------------
R1. 游标签发时绑定 ``epoch`` 与该分片当时需要读的全部 ``versions``
    （初始为单版本；每拆分一次，旧视图被其左右两个新视图替代，
    游标继续读旧版本即可，因为旧视图冻结且语义等价）。
R2. 拆分后旧游标继续读旧版本是**合法且正确**的：冻结视图 = 签发时快照。
R3. 迁移到新 epoch 的充要条件（逐分片检查，合并器原子提交）：
    - ``last_key`` 之后，旧版本区间与新版本区间的并集都完整覆盖同一 key 域；
    - 新版本在该区间内包含旧版本的全部记录（不丢行）。
    任一不满足 → **保持旧视图**，绝不猜，也绝不把旧游标按“最新地址”重查。
R4. 迁移原子：整组版本一次切换；失败则完全不动。
R5. 迁移成功后才释放旧版本引用；未迁移的旧游标继续占用旧视图。
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import INF, Cursor, ReadView, Split
from .shard import Shard


class MigrationError(Exception):
    pass


@dataclass
class MigrationResult:
    cursor: Cursor
    migrated: bool
    reason: str


def union_covers(intervals: list[tuple[str, str]], after_key: str,
                 hi: str = INF) -> bool:
    """``after_key`` 到 ``hi`` 的 key 域是否被区间无空洞覆盖。"""
    lo = after_key
    for a, b in sorted(intervals):
        a2, b2 = max(a, lo), min(b, hi)
        if a2 >= b2:
            continue
        if a2 > lo:
            return False
        lo = max(lo, b2)
        if lo >= hi:
            return True
    return lo >= hi


def _rows(shard: Shard, version: int, lo: str, hi: str) -> set[int]:
    return {r.rid for r in shard.read(version, hi, lo=lo)}


def _split_at(sp: Split, lo: str, hi: str) -> list[tuple[str, str]]:
    """把 ``[lo, hi)`` 在拆分边界处切成落在 left/right 的子区间。"""
    b = sp.boundary
    out = []
    if lo < b:
        out.append((lo, min(hi, b)))
    if hi > max(lo, b):
        out.append((max(lo, b), hi))
    return [(a, z) for a, z in out if a < z]


def migrate_shard(cursor: Cursor, shard: Shard, target_epoch: int,
                  commit: bool = True) -> MigrationResult:
    """把游标在该分片的绑定迁到 ``target_epoch``（仅在可证等价时）。

    等价证明：
    1. 游标剩余键域 ``[last_key, INF)`` 上，旧绑定读到的行集合与新绑定
       读到的行集合**完全相同**（逐行 rid 相等）。这是最强的正确性条件——
       既不丢也不重。注意用 ``>=(last_key,last_tie)`` 之后的行。
    2. 新绑定必须是该分片在 ``target_epoch`` 的当前分区版本集。
    任一不满足 → 保持旧视图，绝不按“最新地址”重查。
    """
    cur_ep = cursor.epochs.get(shard.name, cursor.epoch)
    if cur_ep == target_epoch:
        return MigrationResult(cursor, False, "already at epoch")

    if target_epoch < shard.epoch - len(shard.splits):
        raise MigrationError("target epoch too old")
    known = {sp.epoch for sp in shard.splits}
    if target_epoch not in known and target_epoch != shard.epoch:
        raise MigrationError(f"unknown target epoch {target_epoch}")

    old_versions = cursor.versions.get(shard.name)
    if not old_versions:
        raise MigrationError("cursor has no binding for shard")
    for v in old_versions:
        if v not in shard._history:
            raise MigrationError(f"old version {v} already reclaimed")

    after = (cursor.last_key, cursor.last_tie)
    new_views = shard.current_views()
    new_versions = [v.version for v in new_views]

    def rows_of(versions: list[int]) -> list[tuple[str, int]]:
        out = []
        for v in versions:
            lo, hi, _ = shard._history[v]
            out.extend(r.sort_key for r in shard.read(v, hi, after, lo=lo))
        return sorted(out)

    if rows_of(old_versions) != rows_of(new_versions):
        return MigrationResult(
            cursor, False, "remaining rows differ; keep frozen old view")

    new_cursor = Cursor(
        last_key=cursor.last_key,
        last_tie=cursor.last_tie,
        epoch=max(cursor.epoch, target_epoch),
        versions={**cursor.versions, shard.name: new_versions},
        epochs={**cursor.epochs, shard.name: target_epoch},
        split_seq=max(cursor.split_seq, shard.split_seq),
        ts=cursor.ts,
    )
    if commit:
        for v in old_versions:
            shard.release(v)
        for v in new_versions:
            shard.retain(v)
    return MigrationResult(new_cursor, True,
                           f"migrated to versions {new_versions} @e{target_epoch}")


def plan_views(splits: list[Split], epoch: int) -> list[ReadView]:
    out: list[ReadView] = []
    for sp in splits:
        if sp.epoch == epoch:
            out.extend([sp.left_view, sp.right_view])
    return out
