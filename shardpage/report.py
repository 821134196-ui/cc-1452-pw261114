"""逐页对照报告：单份稳定快照 vs 分片分页会话。

用法: python3 -m shardpage.report [scene]

每个场景输出：
- 逐页 ``顺序`` (与快照的下一段是否严格相等)
- 累计重/漏
- 旧视图占用 (版本 -> 引用数) 与旧视图命中次数
- 迟到/丢弃响应计数
"""

from __future__ import annotations

import sys

from .harness import build_records, run_plain


SCENES = {
    "baseline": dict(splits_at=[], late_at=[], restart_at=[], migrate_after_split=False),
    "split": dict(splits_at=[(3, "s0", "e"), (6, "s2", "c")],
                  late_at=[], restart_at=[], migrate_after_split=False),
    "late": dict(splits_at=[(3, "s0", "e")],
                 late_at=[(4, "s0", "old"), (5, "s0", "old")],
                 restart_at=[], migrate_after_split=False),
    "restart": dict(splits_at=[(3, "s0", "e"), (6, "s2", "c")],
                    late_at=[], restart_at=[4, 7, 10], migrate_after_split=False),
    "migrate": dict(splits_at=[(3, "s0", "e"), (6, "s2", "c")],
                    late_at=[], restart_at=[4, 7], migrate_after_split=True),
    "all": dict(splits_at=[(3, "s0", "e"), (6, "s2", "c")],
                late_at=[(4, "s0", "old"), (7, "s2", "new")],
                restart_at=[5, 8], migrate_after_split=True),
}


def pagewise_report(scene: str, n=300, nshards=4, per_page=10, seed=7) -> str:
    recs = build_records(n, list("abcdefghij"), seed=seed)
    cfg = SCENES[scene]
    result = run_plain(recs, nshards, per_page, seed=seed, **cfg)

    lines = []
    lines.append(f"scene={scene} n={n} shards={nshards} per_page={per_page} seed={seed}")
    lines.append(f"{'page':>4} {'rows':>4} {'order':>7} {'dup':>4}  late  dropped")
    for p in result["pages"]:
        lines.append(
            f"{p['page']:>4} {p['n']:>4} {str(p['order_ok']):>7}"
            f" {p['dup_so_far']:>4}  {len(p['late'])}    {len(p['dropped'])}"
        )
    f = result["final"]
    lines.append("")
    lines.append(f"final: exact_sequence={f['exact_sequence']} rows={f['rows']} "
                 f"duplicates={f['duplicates']} missing={len(f['missing'])} "
                 f"extra={len(f['extra'])} first_divergence={f['first_divergence']}")
    lines.append(f"old_views (version->refs): {result['old_views']}")
    lines.append(f"old_view_hits: {result['old_view_hits']}")
    lines.append(f"dropped late responses: {len(result['dropped'])} "
                 f"{result['dropped'][:6]}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    scenes = argv[1:] or list(SCENES)
    ok = True
    for s in scenes:
        if s not in SCENES:
            print(f"unknown scene {s}; choose from {list(SCENES)}")
            return 2
        txt = pagewise_report(s)
        print(txt)
        print("-" * 72)
        ok = ok and "exact_sequence=True" in txt and "duplicates=0" in txt
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
