# -*- coding: utf-8 -*-
"""B 模块：位置网格离线分析（本机/Pi 均可）。

对每个位置目录的每一帧同时算两种读数并保留失败原因，不删任何样本：
  auto  —— 新：A掩膜自动定位 + 环形参考面 + 顶盖测区（core.depth.measure_cap_auto）
  fixed —— 旧(11-05)：固定参考矩形 + 以零件中心为中心的 16×16 小框（NativeHeightEstimator）
用法：python tools/b_position_grid_analyze.py --grid <目录> [--ref-rect 475 310 45 45]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assemvision.config import Config, load_config
from assemvision.core.depth import (NativeHeightEstimator, locate_part_center,
                                    measure_cap_auto, rectangle_mask)
from assemvision.core.segment import Segmenter
from assemvision.imgio import imread_safe


def green_mask(bgr, lo=(46, 40, 0), hi=(95, 255, 255)):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(lo), np.array(hi)) > 0


def stat(vals, truth):
    if not vals:
        return dict(n=0)
    a = np.array(vals)
    d = dict(n=len(a), mean=float(a.mean()), std=float(a.std()),
             p10_p90=float(np.percentile(a, 90) - np.percentile(a, 10)))
    if truth is not None:
        d["err_vs_truth"] = float(a.mean() - truth)
    return d


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--ref-rect", type=int, nargs=4, default=[475, 310, 45, 45])
    ap.add_argument("--box", type=int, default=16)
    ap.add_argument("--only", nargs="*", default=None, help="只分析这些位置目录名并合并进已有 analysis.json")
    args = ap.parse_args()
    seg = Segmenter(load_config(str(ROOT / "config/workpiece.yaml")))
    cam = load_config(str(ROOT / "config/depth_d435.yaml"))
    old = NativeHeightEstimator(cam)
    out = Path(args.grid) / "analysis.json"
    report = json.loads(out.read_text(encoding="utf-8")) if args.only and out.exists() else {}
    for d in sorted(p for p in Path(args.grid).iterdir() if (p / "meta.json").exists()
                    and (not args.only or p.name in args.only)):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        truth = meta.get("truth_mm")
        rows = []
        for npz in sorted(d.glob("frame_*.npz")):
            bgr = imread_safe(str(npz.with_suffix(".png")))
            pts = np.load(npz)["points_mm"]
            s = seg.segment(bgr, scale=1.0)
            part = s.metal_mask.astype(bool) | s.brass_mask.astype(bool)
            glove = s.glove_mask.astype(bool)
            gm = green_mask(bgr)
            new = measure_cap_auto(pts, part, gm, exclude_mask=glove, bgr=bgr)
            row = dict(frame=npz.stem, auto_ok=new["ok"], auto_mm=new["height_mm"],
                       auto_reason=new["reason"], center=new.get("center_px"),
                       ring_rms=new.get("plane_rms_mm"), spread=new.get("height_spread_mm"))
            loc = locate_part_center(part, None, glove)
            if loc["ok"]:
                cx, cy = (int(round(v)) for v in loc["center"])
                h = args.box // 2
                rect = [cx - h, cy - h, args.box, args.box]
                try:
                    r = old.measure(pts, rectangle_mask(pts.shape[:2], args.ref_rect),
                                    rectangle_mask(pts.shape[:2], rect))
                    row.update(fixed_ok=r["ok"], fixed_mm=r["height_mm"], fixed_reason=r["reason"])
                except ValueError as e:
                    row.update(fixed_ok=False, fixed_mm=None, fixed_reason=str(e))
            else:
                row.update(fixed_ok=False, fixed_mm=None, fixed_reason="未定位：" + loc["reason"])
            rows.append(row)
        report[d.name] = dict(
            truth_mm=truth, frames=len(rows),
            auto=stat([r["auto_mm"] for r in rows if r["auto_ok"]], truth),
            fixed=stat([r["fixed_mm"] for r in rows if r["fixed_ok"]], truth),
            auto_reasons={k: sum(1 for r in rows if r["auto_reason"] == k)
                          for k in {r["auto_reason"] for r in rows}},
            rows=rows)
        a, f = report[d.name]["auto"], report[d.name]["fixed"]
        print(d.name, "truth", truth, "\n  auto ", a, "\n  fixed", f,
              "\n  auto原因", report[d.name]["auto_reasons"])
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False, default=float),
                   encoding="utf-8")
    print("已写", out)


if __name__ == "__main__":
    main()
