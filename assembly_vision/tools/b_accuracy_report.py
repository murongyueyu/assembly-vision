# -*- coding: utf-8 -*-
"""B 模块：顶盖测高数值汇总 + 阶梯精度结论（给老师看的表）。

两种来源（可同时给）：
  --grid DIR   位置目录集（每个子目录含 meta.json 的 truth_mm 与 frame_*.npz/png）：
               用与主程序相同的 CapTracker 重新计算每个位置的读数（高度/圆心/帧内std/有效帧）。
  --log FILE   主程序终端日志：解析 `[auto-height] 测量 ok=… height=… center=… frames=…` 行，
               每行即主程序实际给出的一次测量；需要 --truth 指定卡尺值。
输出 --out 目录下：measurements.csv（逐条）、summary.md（汇总+阶梯结论）。
未知（无效）测量单独列出，不计入误差统计。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assemvision.config import load_config
from assemvision.core.depth import ACCURACY_TIERS, CapTracker, evaluate_accuracy_tiers


def from_grid(grid: Path, seed_spread: float):
    from assemvision.core.segment import Segmenter
    from assemvision.imgio import imread_safe
    seg = Segmenter(load_config(str(ROOT / "config/workpiece.yaml")))
    rows = []
    for d in sorted(p for p in grid.iterdir() if (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        truth = meta.get("truth_mm")
        tr = CapTracker(max_seed_spread_px=seed_spread)
        for npz in sorted(d.glob("frame_*.npz")):
            bgr = imread_safe(str(npz.with_suffix(".png")))
            pts = np.load(npz)["points_mm"]
            s = seg.segment(bgr, scale=1.0)
            part = s.metal_mask.astype(bool) | s.brass_mask.astype(bool)
            green = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV),
                                np.array((46, 40, 0)), np.array((95, 255, 255))) > 0
            tr.add(bgr, pts, part, green, s.glove_mask.astype(bool))
        r = tr.stable()
        rows.append(dict(source="grid", label=d.name, truth_mm=truth, ok=bool(r["ok"]),
                         height_mm=r.get("height_mm"), center_x=(r.get("center_px") or [None, None])[0],
                         center_y=(r.get("center_px") or [None, None])[1],
                         height_std_mm=r.get("height_std_mm"), frames=r.get("frames_valid"),
                         reason=r["reason"]))
    return rows


LOG = re.compile(r"\[auto-height\] 测量 ok=(\w+) height=(\S+) center=(\S+ ?\S*|None) frames=(\S+) reason=(.*)")


def from_log(path: Path, truth: float):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        m = LOG.search(line)
        if not m:
            continue
        ok = m.group(1) == "True"
        h = None if m.group(2) == "None" else float(m.group(2))
        c = re.findall(r"[-\d.]+", m.group(3)) if m.group(3) != "None" else []
        rows.append(dict(source="log", label="#%d" % (len(rows) + 1), truth_mm=truth, ok=ok, height_mm=h,
                         center_x=float(c[0]) if len(c) > 1 else None,
                         center_y=float(c[1]) if len(c) > 1 else None,
                         height_std_mm=None, frames=m.group(4), reason=m.group(5).strip()))
    return rows


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--grid", action="append", default=[], help="位置目录集，可重复")
    ap.add_argument("--log", action="append", default=[], help="主程序日志，可重复")
    ap.add_argument("--truth", type=float, default=None, help="日志的卡尺真值(mm)")
    ap.add_argument("--seed-spread", type=float, default=10.0, help="CapTracker种子散布门槛，与Pi配置一致")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for g in args.grid:
        rows += [dict(r, group=Path(g).name) for r in from_grid(Path(g), args.seed_spread)]
    for lg in args.log:
        if args.truth is None:
            ap.error("--log 需要 --truth")
        rows += [dict(r, group=Path(lg).name) for r in from_log(Path(lg), args.truth)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for r in rows:
        r["error_mm"] = (r["height_mm"] - r["truth_mm"]) if r["ok"] and r["height_mm"] is not None \
            and r["truth_mm"] is not None else None
    with (out / "measurements.csv").open("w", encoding="utf-8-sig", newline="") as f:
        cols = ["group", "label", "truth_mm", "ok", "height_mm", "error_mm", "center_x", "center_y",
                "height_std_mm", "frames", "reason"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.3f" % v if isinstance(v, float) else v) for k, v in r.items() if k in cols})
    lines = ["# 顶盖测高数值汇总", "",
             "高度 = 顶盖相对周围绿垫的局部代表高度（cap_region），不是轮盘顶面，不代表紧固合格。误差 = 读数 − 卡尺真值。", ""]
    for grp in dict.fromkeys(r["group"] for r in rows):
        sub = [r for r in rows if r["group"] == grp]
        okr = [r for r in sub if r["ok"] and r["error_mm"] is not None]
        lines += ["## %s" % grp, "",
                  "| 位置/序号 | 卡尺mm | 读数mm | 误差mm | 圆心(x,y) | 帧内std | 有效帧 | 说明 |", "|---|---:|---:|---:|---|---:|---:|---|"]
        for r in sub:
            if r["ok"]:
                lines.append("| %s | %.2f | %.2f | %+.2f | (%.0f,%.0f) | %s | %s | |" % (
                    r["label"], r["truth_mm"], r["height_mm"], r["error_mm"], r["center_x"], r["center_y"],
                    "%.2f" % r["height_std_mm"] if r["height_std_mm"] is not None else "-", r["frames"]))
            else:
                lines.append("| %s | %s | **未知** | - | - | - | - | %s |" % (
                    r["label"], "%.2f" % r["truth_mm"] if r["truth_mm"] is not None else "-", r["reason"][:40]))
        if okr:
            hs = np.array([r["height_mm"] for r in okr]); er = np.array([r["error_mm"] for r in okr])
            lines += ["", "有效 %d 次、未知 %d 次；读数均值 %.2f，范围 %.2f～%.2f（跨度 %.2f），标准差 %.2f；"
                      "误差均值 %+.2f，最大绝对误差 %.2f mm。" % (
                          len(okr), len(sub) - len(okr), hs.mean(), hs.min(), hs.max(), hs.max() - hs.min(),
                          hs.std(), er.mean(), np.abs(er).max())]
            ev = evaluate_accuracy_tiers(er, n_unknown=len(sub) - len(okr))
            lines += ["", "阶梯精度验收（满足任意一档即通过，未知不计入误差）：", "",
                      "| 误差在 | 要求占比 | 实际占比 | 该档 |", "|---:|---:|---:|---|"]
            for t in ev["tiers"]:
                lines.append("| %.1f mm 内 | ≥%d%% | %.0f%% | %s |" % (
                    t["limit_mm"], round(t["need"] * 100), t["fraction"] * 100, "✓" if t["passed"] else "✗"))
            lines += ["", "**结论：%s**%s" % ("通过" if ev["passed"] else "不通过",
                      "（最严通过档：%.1f mm）" % ev["strictest_passed"] if ev["passed"] else ""), ""]
        else:
            lines += ["", "没有有效测量。", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("已写", out / "summary.md", "和", out / "measurements.csv", "（%d 条）" % len(rows))


if __name__ == "__main__":
    main()
