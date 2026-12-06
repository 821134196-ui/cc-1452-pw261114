"""分片存储：按键区间分区 + 不可变版本 + 拆分 + 旧视图保留。

模型
----
- 一个分片维护**当前分区**：若干互不重叠的键区间 ``[lo, hi)``，
  每个区间绑定一个**不可变版本**。
- 拆分：找到包含边界的区间，把它替换为 ``left``/``right`` 两个新版本，
  二者 epoch 同时在拆分点 +1。父区间版本被冻结、保留。
- 读：只读某个**具体版本**（该版本记录按其区间内的数据）。
- 每次写入生成该区间的新版本，历史版本保留供旧游标读取。

这样同一分片可以多次拆分，不同半区各自演进，旧游标仍能读其绑定版本。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .model import INF, ReadView, Record, Split, sort_key


@dataclass
class RangeView:
    lo: str
    hi: str
    version: int
    epoch: int


@dataclass
class Shard:
    name: str
    epoch: int = 0
    split_seq: int = 0
    # version -> (lo, hi, records)
    _history: dict[int, tuple[str, str, list[Record]]] = field(default_factory=dict)
    _next_version: int = 1
    _ranges: list[RangeView] = field(default_factory=list)
    view_refs: dict[int, int] = field(default_factory=dict)
    splits: list[Split] = field(default_factory=list)
    _sorted_cache: dict[int, list[Record]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self._history:
            self._history[0] = ("", INF, [])
        if not self._ranges:
            self._ranges = [RangeView("", INF, 0, self.epoch)]

    # ---- 当前分区 -----------------------------------------------------
    def current_views(self) -> list[ReadView]:
        return [
            ReadView(self.name, r.version, r.hi, r.epoch, r.lo)
            for r in sorted(self._ranges, key=lambda x: x.lo)
        ]

    def current_versions(self) -> set[int]:
        return {r.version for r in self._ranges}

    # ---- 写路径 -------------------------------------------------------
    def _range_for(self, key: str) -> int:
        for i, r in enumerate(self._ranges):
            if r.lo <= key < r.hi:
                return i
        # 键落在所有区间之外：归入 hi==INF 的区间（无则最后一个）
        for i, r in enumerate(self._ranges):
            if r.hi == INF:
                return i
        return len(self._ranges) - 1

    def put(self, rec: Record) -> None:
        i = self._range_for(rec.key)
        rv = self._ranges[i]
        lo, hi = rv.lo, rv.hi
        data = list(self._history[rv.version][2])
        data.append(rec)
        data.sort(key=sort_key)
        v = self._next_version
        self._next_version += 1
        self._history[v] = (lo, hi, data)
        self._ranges[i] = RangeView(lo, hi, v, rv.epoch)
        self._sorted_cache.pop(v, None)

    def split(self, boundary: str) -> Split | None:
        """拆分包含 ``boundary`` 的区间，父版本保留。

        边界落在已有分区边界上 → 无事可做，返回 ``None``。
        边界越界（不可能，区间覆盖全域）→ 也返回 ``None``。
        """
        i = self._range_for(boundary)
        rv = self._ranges[i]
        if not (rv.lo < boundary < rv.hi):
            return None
        lo, hi = rv.lo, rv.hi
        parent = ReadView(self.name, rv.version, hi, rv.epoch, lo)
        old_epoch = rv.epoch
        epoch = self.epoch + 1
        # 分区内所有区间共享“当前 epoch”；增量拆分只推进整体 epoch
        self.epoch = epoch
        self.split_seq += 1

        data = self._history[rv.version][2]
        left_data = [r for r in data if r.key < boundary]
        right_data = [r for r in data if r.key >= boundary]
        lv, rrv = self._next_version, self._next_version + 1
        self._next_version += 2
        self._history[lv] = (lo, boundary, left_data)
        self._history[rrv] = (boundary, hi, right_data)
        self._ranges[i:i + 1] = [
            RangeView(lo, boundary, lv, epoch),
            RangeView(boundary, hi, rrv, epoch),
        ]
        self._sorted_cache.pop(lv, None)
        self._sorted_cache.pop(rrv, None)

        left = ReadView(self.name, lv, boundary, epoch, lo)
        right = ReadView(self.name, rrv, hi, epoch, boundary)
        sp = Split(boundary, parent, left, right, epoch, self.split_seq)
        self.splits.append(sp)
        self.view_refs[rv.version] = self.view_refs.get(rv.version, 0) + 1
        return sp

    # ---- 读路径 -------------------------------------------------------
    def _sorted(self, version: int) -> list[Record]:
        if version not in self._sorted_cache:
            self._sorted_cache[version] = sorted(
                self._history[version][2], key=sort_key)
        return self._sorted_cache[version]

    def read(self, version: int, newto: str = INF,
             after: tuple[str, int] | None = None, lo: str = "") -> list[Record]:
        if version not in self._history:
            raise KeyError(f"{self.name}: unknown version {version}")
        out = []
        for rec in self._sorted(version):
            if rec.key >= newto:
                break
            if rec.key < lo:
                continue
            if after is not None and rec.sort_key <= after:
                continue
            out.append(rec)
        return out

    def view(self, version: int) -> ReadView:
        lo, hi, _ = self._history[version]
        # 版本自身的区间才是权威；epoch 取当前分区中该版本的 epoch（若有）
        ep = next((r.epoch for r in self._ranges if r.version == version), self.epoch)
        return ReadView(self.name, version, hi, ep, lo)

    def version_bounds(self, version: int) -> tuple[str, str]:
        lo, hi, _ = self._history[version]
        return lo, hi

    # ---- 引用 / 回收 ---------------------------------------------------
    def retain(self, version: int, delta: int = 1) -> None:
        self.view_refs[version] = self.view_refs.get(version, 0) + delta

    def release(self, version: int) -> None:
        cur = self.view_refs.get(version, 0)
        if cur:
            self.view_refs[version] = cur - 1

    def live_old_views(self) -> dict[int, int]:
        cur = self.current_versions()
        return {v: n for v, n in self.view_refs.items() if n > 0 and v not in cur}

    def reclaimable(self) -> list[int]:
        cur = self.current_versions()
        return [v for v, n in self.view_refs.items() if n == 0 and v not in cur]

    def reclaim(self, version: int) -> bool:
        if self.view_refs.get(version, 0) > 0 or version in self.current_versions():
            return False
        if version not in self._history:
            return False
        del self._history[version]
        self._sorted_cache.pop(version, None)
        self.view_refs.pop(version, None)
        return True

    def occupancy(self) -> dict:
        live = self.live_old_views()
        return {
            "live_refs": live,
            "live_count": len(live),
            "reclaimable": self.reclaimable(),
            "history_versions": len(self._history),
            "current_versions": sorted(self.current_versions()),
        }
