"""查询合并器。

分页算法
--------
- 对每个分片、每个绑定版本，读取 ``newto`` 内、``after`` 之后的记录。
- 按全局 ``(key, tie)`` 归并；取前 ``limit`` 条。
- 页末位置写回游标；游标版本集合原样保留（除非显式迁移）。

不能“按某一刻的最新地址重新请求”
--------------------------------
合并器**只**用 ``cursor.versions`` 指定的版本。若游标未绑定某分片，
首次请求以该分片当前版本签发绑定。任何重组都不得绕过绑定。

迟到响应 (late shard)
----------------------
分片响应带 ``(shard, version, epoch, split_seq)`` 标签。合并器只接受
与当前游标绑定匹配的版本数据；不匹配的迟到包被丢弃并记录，
**不会**把旧视图的行混入新页（否则重漏）。
迟到的当页响应若属于同一请求代次，可等待；超时则标记 ``late_shards``
并在下一页重试，但游标仍停在已确认的最末位置，安全性优先。

合并进程重启
------------
- 合并器无内存态：每次请求携带游标即可恢复。
- 幂等键 ``(epoch, split_seq, versions)``：重启后若版本仍存在则继续；
  若已回收，则抛 ``CursorExpired``，绝不静默降级到最新版本。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .model import Cursor, Page, ReadView, Record, sort_key
from .cursor import MigrationError, migrate_shard
from .shard import Shard


class CursorExpired(Exception):
    pass


@dataclass
class ShardResponse:
    """分片的一次读取结果。

    一个分片在任何时刻可能由若干分区版本共同组成，因此响应携带
    ``versions`` 集合（而非单版本）。合并器要求响应版本的集合与游标
    绑定的集合**完全一致**；不一致即视为过期/错视图并丢弃。
    """
    shard: str
    versions: list[int]
    epoch: int
    split_seq: int
    records: list[Record]
    ok: bool = True
    # 模拟延迟到达代次；合并器可据此丢弃过期响应
    gen: int = 0

    @property
    def version(self) -> int:
        return self.versions[0] if self.versions else -1


@dataclass
class Merger:
    shards: dict[str, Shard]
    clock: int = 0
    # 已丢弃的迟到/过期响应（诊断）
    dropped: list[tuple[str, int, str]] = field(default_factory=list)
    # 本次统计：命中的旧视图
    old_view_hits: dict[str, int] = field(default_factory=dict)

    # ---- 视图集合解析 -------------------------------------------------
    def resolve_views(self, cursor: Cursor | None,
                       gen: int = 0) -> dict[str, list[ReadView]]:
        if cursor is None:
            return {n: s.current_views() for n, s in self.shards.items()}
        out: dict[str, list[ReadView]] = {}
        for name, shard in self.shards.items():
            versions = cursor.versions.get(name)
            if versions is None:
                # 未绑定的分片：以当前分区签发绑定（首次出现）
                out[name] = shard.current_views()
                continue
            for v in versions:
                if v not in shard._history:
                    raise CursorExpired(
                        f"cursor epoch {cursor.epoch} needs "
                        f"{name}:v{v}, reclaimed")
            # 视图区间以版本自身区间为准（epoch 用游标绑定的分片纪元）
            ep = cursor.epochs.get(name, cursor.epoch)
            out[name] = [shard.view(v) for v in versions]
            # 覆盖 epoch 到视图上，便于诊断
            out[name] = [
                ReadView(v.shard, v.version, v.newto, ep, v.lo)
                for v in out[name]
            ]
        return out

    @staticmethod
    def _tag(resp: "ShardResponse") -> int:
        return resp.version

    # ---- 分片请求 -----------------------------------------------------
    def _fetch(self, name: str, views: list[ReadView],
               after: tuple[str, int] | None) -> list[Record]:
        shard = self.shards[name]
        recs: list[Record] = []
        for v in views:
            recs.extend(shard.read(v.version, v.newto, after, lo=v.lo))
        recs.sort(key=sort_key)
        return recs

    def _accept(self, resp: ShardResponse, views: dict[str, list[ReadView]],
                cursor: Cursor, gen: int) -> bool:
        """迟到/过期响应裁决（版本集合/代次/键域三重校验）。"""
        bound = {v.version for v in views.get(resp.shard, [])}
        if set(resp.versions) != bound:
            self.dropped.append((resp.shard, self._tag(resp), "version-not-bound"))
            return False
        if resp.gen < gen:
            self.dropped.append((resp.shard, resp.version, "stale-generation"))
            return False
        bound_epoch = (
            cursor.epochs.get(resp.shard, cursor.epoch) if cursor else 0
        )
        if cursor is not None and resp.epoch < bound_epoch:
            self.dropped.append((resp.shard, resp.version, "older-epoch"))
            return False
        # 即使是绑定版本，也不得回传游标之前的行（防合并器/分片侧漏洞）
        if cursor is not None and any(
            r.sort_key <= (cursor.last_key, cursor.last_tie)
            for r in resp.records
        ):
            self.dropped.append((resp.shard, resp.version, "rows-before-cursor"))
            return False
        return True

    # ---- 翻页 ---------------------------------------------------------
    def page(self, cursor: Cursor | None, limit: int,
             responses: dict[str, ShardResponse] | None = None,
             gen: int = 0,
             late_grace_responses: dict[str, ShardResponse] | None = None,
             ) -> Page:
        """返回下一页。

        ``responses`` 提供“按时”响应；``late_grace_responses`` 提供
        迟到但仍在宽限窗口内的响应。两者都按版本裁决。
        未提供响应的分片由合并器自行按绑定版本读取（模拟本地读）。
        """
        views = self.resolve_views(cursor, gen)
        after = (cursor.last_key, cursor.last_tie) if cursor else None

        with_rows: dict[str, list[Record]] = {}
        late: list[str] = []
        responses = responses or {}
        late_grace_responses = late_grace_responses or {}

        for name, vlist in views.items():
            if name in late_grace_responses:
                resp = late_grace_responses[name]
                if self._accept(resp, views, cursor, gen):
                    with_rows[name] = sorted(resp.records, key=sort_key)
                    late.append(name)
                else:
                    with_rows[name] = self._fetch(name, vlist, after)
                    late.append(name)
            elif name in responses:
                resp = responses[name]
                if self._accept(resp, views, cursor, gen):
                    with_rows[name] = sorted(resp.records, key=sort_key)
                else:
                    with_rows[name] = self._fetch(name, vlist, after)
            else:
                with_rows[name] = self._fetch(name, vlist, after)

        merged = sorted(
            (r for rows in with_rows.values() for r in rows), key=sort_key
        )
        page_recs = merged[:limit]
        has_more = len(merged) > limit
        next_cursor = None
        if page_recs:
            last = page_recs[-1]
            if has_more or self._may_have_more(views, last):
                versions = (
                    {n: [v.version for v in vl] for n, vl in views.items()}
                )
                epochs: dict[str, int] = {}
                for n, vl in views.items():
                    if cursor is not None and n in cursor.epochs:
                        epochs[n] = cursor.epochs[n]
                    else:
                        epochs[n] = max((v.epoch for v in vl), default=0)
                next_cursor = Cursor(
                    last_key=last.key, last_tie=last.rid,
                    epoch=cursor.epoch if cursor else 0,
                    versions=versions,
                    epochs=epochs,
                    split_seq=cursor.split_seq if cursor else 0,
                    ts=self.clock,
                )
        if page_recs:
            for n, vl in views.items():
                cur_versions = self.shards[n].current_versions()
                if any(v.version not in cur_versions for v in vl):
                    self.old_view_hits[n] = self.old_view_hits.get(n, 0) + 1
        return Page(page_recs, next_cursor,
                    views_used={n: vl[0] for n, vl in views.items()}, late_shards=late)

    def _may_have_more(self, views: dict[str, list[ReadView]],
                       last: Record) -> bool:
        for name, vl in views.items():
            for v in vl:
                if v.newto <= last.key:
                    continue
                if any(r.sort_key > last.sort_key
                       for r in self.shards[name].read(v.version, v.newto,
                                                       last.sort_key, lo=v.lo)):
                    return True
        return False

    # ---- 迁移 ---------------------------------------------------------
    def try_migrate(self, cursor: Cursor, targets: dict[str, int]) -> tuple[Cursor, dict[str, str]]:
        """对多个分片原子迁移到目标 epoch；任一失败则全不迁移。

        ``targets``: shard -> target_epoch。返回 (游标, 每分片结果说明)。
        """
        staged: dict[str, MigrationResult] = {}
        notes: dict[str, str] = {}
        try:
            for name, ep in targets.items():
                if name not in self.shards:
                    raise MigrationError(f"unknown shard {name}")
                res = migrate_shard(cursor, self.shards[name], ep, commit=False)
                staged[name] = res
                notes[name] = res.reason
                if not res.migrated:
                    return cursor, notes      # 不可迁移：保持旧视图
        except MigrationError as e:
            notes["error"] = str(e)
            return cursor, notes
        # 全部可迁移，才真正变更引用计数（原子提交）
        for name, res in staged.items():
            shard = self.shards[name]
            for v in cursor.versions.get(name, []):
                shard.release(v)
            for v in res.cursor.versions[name]:
                shard.retain(v)
        # 签发合并后的新游标
        new_versions = dict(cursor.versions)
        new_epoch = cursor.epoch
        new_seq = cursor.split_seq
        for name, res in staged.items():
            if not res.migrated:
                continue
            new_versions[name] = res.cursor.versions[name]
            new_epoch = max(new_epoch, res.cursor.epoch)
            new_seq = max(new_seq, res.cursor.split_seq)
        new = Cursor(
            last_key=cursor.last_key, last_tie=cursor.last_tie,
            epoch=new_epoch, versions=new_versions, split_seq=new_seq,
            ts=cursor.ts,
        )
        return new, notes
