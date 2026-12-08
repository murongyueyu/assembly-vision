# -*- coding: utf-8 -*-
"""A 舵盘辐条：在真机原图上离线评估 spoke_check（逐例 csv + 叠加图）。

  & 'D:\\02_DevTools\\Python\\miniconda\\envs\\yolov11\\python.exe' eval_spokes.py 20261208 --out 20261208_eval

真值只取自文件名前缀：full=完整、miss1=缺1、miss2adj/miss2gap=缺2、glove=遮挡（应未知或完整，不得报缺）。
方位真值没有自动来源 —— 叠加图要人工看（csv 里留了「方位人工核对」列）。
★ 种子圆心：这里用限定窗口的霍夫圆模拟「A 给出的 P3_wheel 质心」；主程序接线时换成质心。
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "assembly_vision"
sys.path.insert(0, str(ROOT))
from assemvision.config import load_config            # noqa: E402
from assemvision.imgio import imread_safe, imwrite_safe  # noqa: E402
from assemvision.core import spoke_check as sc         # noqa: E402

EXPECT = {"full": (sc.COMPLETE, 0), "miss1": (sc.INCOMPLETE, 1),
          "miss2adj": (sc.INCOMPLETE, 2), "miss2gap": (sc.INCOMPLETE, 2),
          "miss2gap1": (sc.INCOMPLETE, 2), "miss2gap2": (sc.INCOMPLETE, 2),
          "miss2opp": (sc.INCOMPLETE, 2), "miss3": (sc.INCOMPLETE, 3),
          "glove": ("遮挡", None)}
# 验证集（val1，2026-12-08）标签形如 full-front_03：组 = 「-」前的部分，面 = 「-」后的部分


def hough_seed(bgr, win):
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=3, param1=100, param2=15,
                         minRadius=22, maxRadius=40)
    if c is None:
        return None
    x0, y0, x1, y1 = win
    for x, y, r in c[0][:60]:
        if x0 < x < x1 and y0 < y < y1:
            return float(x), float(y)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--win", default="220,200,400,360", help="种子搜索窗口 x0,y0,x1,y1（像素）")
    ap.add_argument("--workpiece", default=str(ROOT / "config" / "workpiece.yaml"))
    ap.add_argument("--set-name", default="开发集", help="开发集 / 验证集（只影响末行说明）")
    ap.add_argument("--spoke-cfg", default=str(ROOT / "config" / "spoke_check.yaml"))
    a = ap.parse_args()
    p = sc.load_params(load_config(a.spoke_cfg), load_config(a.workpiece))
    win = tuple(int(v) for v in a.win.split(","))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(a.folder, "*.png"))):
        name = os.path.basename(f)[:-4]
        if name.startswith(("_", "probe")):
            continue
        grp = name.rsplit("_", 1)[0]
        im = imread_safe(f)
        seed = hough_seed(im, win)
        r = sc.check_spokes(im, seed, p) if seed else sc.SpokeCheckResult(status=sc.UNKNOWN, reason="无种子")
        exp_status, exp_n = EXPECT.get(grp.split("-")[0], ("?", None))
        if exp_status == "遮挡":
            ok = r.status == sc.UNKNOWN or r.status == sc.COMPLETE   # 遮挡帧不得报缺
            verdict = "符合" if ok else "★误报缺"
        else:
            ok = r.status == exp_status and (exp_n is None or r.n_missing == exp_n)
            verdict = "符合" if ok else ("未知" if r.status == sc.UNKNOWN else "★错判")
        rows.append(dict(file=name, group=grp, expect=exp_status if exp_n is None else "%s/%d" % (exp_status, exp_n),
                         result=r.summary(), verdict=verdict,
                         cx=None if r.center is None else round(r.center[0], 1),
                         cy=None if r.center is None else round(r.center[1], 1),
                         R=round(r.radius_px, 2), ring_cov=round(r.ring_cov, 3),
                         comb=round(r.comb_contrast, 3),
                         inner=" ".join("%.2f" % s.inner_val for s in r.sectors),
                         outer=" ".join("%.2f" % s.outer_val for s in r.sectors),
                         glove=" ".join("%.2f" % s.glove_frac for s in r.sectors),
                         方位人工核对=""))
        vis = sc.draw_result(im, r, p)
        if r.center is not None:
            cx, cy = int(r.center[0]), int(r.center[1])
            crop = vis[max(0, cy - 60):cy + 60, max(0, cx - 60):cx + 60]
            crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            cv2.putText(crop, "%s %s" % (name, verdict), (4, 14), 0, 0.45, (255, 255, 255), 1)
            imwrite_safe(str(out / (name + ".png")), crop)
        print("%-14s %-18s R=%5.2f comb=%.2f %s | in %s | out %s" % (
            name, r.summary()[:18], r.radius_px, r.comb_contrast, verdict, rows[-1]["inner"], rows[-1]["outer"]))
    with open(out / "results.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(r["verdict"] == "符合" for r in rows)
    note = ("阈值在这批图上定的，不是准确率" if a.set_name == "开发集"
            else "阈值未在这批图上调过；小样本，不是总体准确率")
    print("符合 %d / %d（%s，%s）" % (n_ok, len(rows), a.set_name, note))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
