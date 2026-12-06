"""跨分片排序分页 —— 基础类型与契约。

核心契约（本文件定义，全模块遵守）：

1. **总序 (total order)** 由 ``(key, tie)`` 组成，其中 ``key`` 为业务键，
   允许重复；``tie`` 是**唯一且稳定**的决胜字段（本服务用不变的 ``rid``
   记录 id）。没有 tie 就无法在重复键上定义“第 k 页”，也就无法做重漏检查。
   ``sort_key(record) -> (key, tie)``。

2. **读视图 (read view)**：每个分片把数据切成若干不可变版本。
   ``ReadView(shard, version, newto, epoch)``。
   ``newto`` 是本地键的**上界（开区间）**：本视图只含 ``key < newto`` 的记录。
   因此同一逻辑键区间 ``[lo, newto)`` 可能被多个视图拥有（新旧视图重叠），
   但**同一逻辑键区间在一个 epoch 的切分里只应有一个“权威新视图”**。
   ``epoch`` 单调增，每次拆分 +1。

3. **拆分边界 (split boundary)**：拆分时父视图被冻结，同时产生
   - 旧视图 ``old``（覆盖拆分前的完整区间，冻结、只读、可被旧游标继续读）
   - 新视图 ``left`` / ``right``（覆盖拆分后子区间，epoch 更新）
   ``Split(boundary, old_view, left_view, right_view, epoch, split_seq)``。
   ``split_seq`` 单调增，用于排序/仲裁。

4. **游标 (cursor)**：``Cursor`` 记录上次页末位置 ``(key, tie)``，
   以及**发出时的视图绑定**：``epoch`` + 每个 shard 的 ``version`` +
   该 epoch 下的切分描述。游标一旦签发，其语义是“在签发时的视图集合上，
   继续读 ``(key, tie)`` 之后的行”。合并器**不得**把旧游标悄悄重定向到
   最新地址——那会改变分页语义（重漏）。允许的只有显式迁移（见
   ``cursor.py``），且迁移必须保持视图不变或证明等价。

5. **合并器 (merger)**：对每个分片，按游标绑定的版本请求，
   用 ``(shard, view)`` 组装视图集合；对迟到响应/重启，靠
   ``epoch`` + ``split_seq`` + 版本号做幂等裁决（见 ``merger.py``）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


INF = "￿"  # 键上界哨兵（UTF-8 最大 BMP 字符，高于任何常规业务键）


def sort_key(record: "Record") -> tuple[Any, Any]:
    """全局排序键 ``(key, tie)``。tie 必须唯一、稳定。"""
    return (record.key, record.rid)


@dataclass(frozen=True, order=True)
class Record:
    key: str
    rid: int          # 稳定唯一 tie-breaker
    payload: str = ""

    @property
    def sort_key(self) -> tuple[str, int]:
        return (self.key, self.rid)


@dataclass(frozen=True)
class ReadView:
    """不可变读视图。``[lo, newto)`` 为本视图负责的键区间。"""
    shard: str
    version: int          # 分片内单调增的版本号
    newto: str = INF
    epoch: int = 0
    lo: str = ""

    def contains(self, rec: Record) -> bool:
        return self.lo <= rec.key < self.newto


@dataclass(frozen=True)
class Split:
    """一次拆分事件的不可变描述。"""
    boundary: str                 # 拆分点：右半从 boundary 开始
    old_view: ReadView
    left_view: ReadView
    right_view: ReadView
    epoch: int
    split_seq: int                # 全局单调增

    def covers_key(self, key: str) -> bool:
        return self.old_view.contains(Record(key, 0))

    def owner_in_epoch(self, key: str) -> ReadView:
        """在本次拆分后的新 epoch 中，key 归属哪个新视图。"""
        if key < self.boundary:
            return self.left_view
        return self.right_view


@dataclass(frozen=True)
class Cursor:
    """分页游标。绑定签发时的视图集合，而非“最新地址”。"""
    last_key: str
    last_tie: int
    epoch: int                      # 全局纪元（各分片纪元的最大值，便于展示）
    # shard -> 该分片上本游标继续翻页需读的全部版本（拆分后可能 >1 个）
    versions: dict[str, list[int]] = field(default_factory=dict)
    # shard -> 该分片签发时的纪元（迟到响应用它判断新旧）
    epochs: dict[str, int] = field(default_factory=dict)
    # 签发时生效的拆分序列（此后出现的拆分不应静默改写本游标语义）
    split_seq: int = 0
    ts: int = 0                     # 签发时刻（逻辑时钟）

    def after(self, rec: Record) -> bool:
        return rec.sort_key > (self.last_key, self.last_tie)

    def to_dict(self) -> dict[str, Any]:
        return {
            "last_key": self.last_key,
            "last_tie": self.last_tie,
            "epoch": self.epoch,
            "versions": {k: list(v) for k, v in self.versions.items()},
            "epochs": dict(self.epochs),
            "split_seq": self.split_seq,
            "ts": self.ts,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Cursor":
        return cls(
            last_key=d["last_key"],
            last_tie=int(d["last_tie"]),
            epoch=int(d["epoch"]),
            versions={k: [int(x) for x in v] for k, v in d.get("versions", {}).items()},
            epochs={k: int(v) for k, v in d.get("epochs", {}).items()},
            split_seq=int(d.get("split_seq", 0)),
            ts=int(d.get("ts", 0)),
        )


@dataclass
class Page:
    records: list[Record]
    next_cursor: Cursor | None
    # 本页各分片请求命中的视图（诊断 + 契约测试用）
    views_used: dict[str, ReadView] = field(default_factory=dict)
    late_shards: list[str] = field(default_factory=list)
