# -*- coding: utf-8 -*-
"""离线分析：从 record_crop.py 的录像里追踪立柱细端头的转角，数圈数。

方法（只用图像，不用深度、不依赖主程序标定）：
 1. 底座圆心用「铜色大圆」在静止帧里定（拧紧后的稳定帧）。
 2. 逐帧在底座圆内找「细端头高光」：低饱和 + 高亮度 + 不是手套蓝色的小亮斑。
 3. 细端轨迹是绕立柱轴的圆：用全部有效点拟合圆心(cx,cy)与半径 r，角度 = atan2(y-cy, x-cx)。
 4. 角度解缠绕（相邻有效帧之间取 ±180° 内的最小差；掉帧/遮挡太久则标记「失去追踪」不硬连）。
 5. 总圈数 = 累计转角 / 360°。遮挡/丢失统计一并输出。
用法：python analyze_turns.py 数据\a_normal [--true-turns 5] [--out 目录]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mjpg_io import Mjpg                                          # noqa: E402


def fit_circle(pts: np.ndarray):
    """代数拟合圆（Kåsa）。返回 cx, cy, r。"""
    x, y = pts[:, 0], pts[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x ** 2 + y ** 2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0], sol[1]
    r = np.sqrt(max(sol[2] + cx ** 2 + cy ** 2, 0))
    return cx, cy, r


def find_base(frame):
    """在一帧里找底座（大铜圆）圆心与半径（ROI 坐标）。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] >= 10) & (hsv[..., 0] <= 45) & (hsv[..., 1] >= 30)
         & (hsv[..., 1] <= 180) & (hsv[..., 2] >= 90)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c for c in cs if 8000 < cv2.contourArea(c) < 40000]
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    (cx, cy), r = cv2.minEnclosingCircle(c)
    return cx, cy, r


def tip_candidates(frame, base, search_r):
    """细端头高光候选：返回 [(x, y, area, score)]（ROI 坐标）。"""
    bx, by, br = base
    x0, y0 = int(bx - search_r), int(by - search_r)
    x1, y1 = int(bx + search_r), int(by + search_r)
    sub = frame[max(y0, 0):y1, max(x0, 0):x1]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    glove = (h >= 85) & (h <= 125) & (s >= 60)
    bright = (v >= 175) & (s <= 110) & (~glove)
    m = bright.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if 12 <= a <= 600:
            out.append((cen[i][0] + max(x0, 0), cen[i][1] + max(y0, 0), a))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--true-turns", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--static-from", type=float, default=None, help="秒，此后视为静止(取基准帧)")
    a = ap.parse_args()
    m = Mjpg(a.base)
    n = len(m)
    host = np.array([float(r["host_s"]) for r in m.rows])
    out = a.out or os.path.dirname(a.base)
    name = os.path.basename(a.base)
    # 基准帧：最后 1 秒的中间帧（手已拿开）
    ref_i = int(np.searchsorted(host, host[-1] - 1.0))
    ref = m.frame(ref_i)
    base = find_base(ref)
    print("基准帧", ref_i, "底座圆", base)
    if base is None:
        print("找不到底座，停止")
        return 1
    bx, by, br = base
    # 逐帧候选
    cand = []
    for i in range(n):
        f = m.frame(i)
        cs = tip_candidates(f, base, br * 0.75)
        cand.append(cs)
    # 基准帧的细端位置 = 离底座圆心偏下、面积合适的亮斑；这里取最后一帧候选中面积最大者
    last = cand[ref_i]
    print("基准帧候选", [(round(c[0], 1), round(c[1], 1), int(c[2])) for c in last])
    np.save(os.path.join(out, name + ".cand.npy"), np.array(
        [(i, c[0], c[1], c[2]) for i, cs in enumerate(cand) for c in cs], dtype=float))
    print("总候选数", sum(len(c) for c in cand), "有候选的帧", sum(1 for c in cand if c), "/", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
