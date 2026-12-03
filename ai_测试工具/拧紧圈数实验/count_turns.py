# -*- coding: utf-8 -*-
"""数圈数：用静态实验拟合出的转动圆（圆心/半径）逐帧找细端头亮环，解缠绕角度，累计转角。

★ 结果只代表本次三段录像（戴手套、固定机位、1080p），不是准确率；真值来自用户口述圈数。
输出：每段的 有效帧比例、最长连续丢失、累计转角/360(=数出的圈数)、与口述圈数对比。
角度约定：图像坐标 atan2(dy,dx)，y 向下；松开=角度减小，拧紧=角度增大（本次实测）。
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mjpg_io import Mjpg                                          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CX, CY, RR = 419.7, 510.1, 15.8          # 静态实验(d_static)拟合的转动圆（ROI 坐标）


def detect(f, tol=6.0, min_peak=8.0):
    """在转动圆的环带内找最强的亮环峰值。返回 (x, y, peak, glove_frac) 或 None。"""
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    glove = ((hsv[..., 0] >= 85) & (hsv[..., 0] <= 125) & (hsv[..., 1] >= 60))
    dog = cv2.GaussianBlur(g, (0, 0), 3) - cv2.GaussianBlur(g, (0, 0), 6)
    y0, y1, x0, x1 = 440, 580, 350, 490
    dsub = dog[y0:y1, x0:x1].copy()
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(xx - CX, yy - CY)
    gl = cv2.dilate(glove.astype(np.uint8), np.ones((9, 9), np.uint8))[y0:y1, x0:x1].astype(bool)
    dsub[(np.abs(rr - RR) > tol) | gl] = -1e9
    k = int(np.argmax(dsub))
    iy, ix = np.unravel_index(k, dsub.shape)
    peak = float(dsub[iy, ix])
    gfrac = float(glove[y0:y1, x0:x1][rr < 40].mean())
    if peak < min_peak:
        return None, gfrac
    return (ix + x0, iy + y0, peak), gfrac


def run(base, true_turns):
    m = Mjpg(base)
    n = len(m)
    host = np.array([float(r["host_s"]) for r in m.rows])
    ang = np.full(n, np.nan)
    gfr = np.zeros(n)
    for i in range(n):
        d, gf = detect(m.frame(i))
        gfr[i] = gf
        if d is not None:
            ang[i] = np.degrees(np.arctan2(d[1] - CY, d[0] - CX))
    valid = ~np.isnan(ang)
    # 解缠绕：只在相邻有效点之间取 ±180° 内最小差；超过 120°/帧间隔视为不连续，不累计
    cum, last_i, last_a, steps, jumps = 0.0, None, None, [], 0
    series = np.full(n, np.nan)
    for i in np.where(valid)[0]:
        if last_a is not None:
            gap = i - last_i
            d = (ang[i] - last_a + 180) % 360 - 180
            if abs(d) <= 60 * max(gap, 1) and abs(d) < 150:
                cum += d
            else:
                jumps += 1
        series[i] = cum
        last_i, last_a = i, ang[i]
    # 丢失统计
    maxgap, run_ = 0, 0
    for v in valid:
        run_ = 0 if v else run_ + 1
        maxgap = max(maxgap, run_)
    hand = gfr > 0.05
    out = dict(name=os.path.basename(base), frames=n, valid_frac=float(valid.mean()),
               hand_frac=float(hand.mean()), valid_when_hand=float(valid[hand].mean()) if hand.any() else None,
               max_lost_frames=int(maxgap), max_lost_s=float(maxgap / 30.0), jumps=jumps,
               cum_deg=float(cum), turns_counted=float(abs(cum) / 360.0), true_turns=true_turns)
    np.save(base + ".track.npy", np.c_[host, ang, series, gfr])
    return out


if __name__ == "__main__":
    data = os.path.join(HERE, "数据")
    jobs = [("a_normal", 5), ("b_three", 3), ("c_slow", 5)]
    only = sys.argv[1:] or [j[0] for j in jobs]
    res = []
    for nm, tt in jobs:
        if nm in only:
            r = run(os.path.join(data, nm), tt)
            print(json.dumps(r, ensure_ascii=False))
            res.append(r)
    json.dump(res, open(os.path.join(data, "count_results.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
