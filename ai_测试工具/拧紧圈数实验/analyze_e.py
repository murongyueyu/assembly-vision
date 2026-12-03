# -*- coding: utf-8 -*-
"""e 段分析：逐帧提取 手套占比 / 圆盘 / 黑色标记重心 / 细端头亮点，输出 e_feat.npy。
列：index, host_s, glove, disc_cx, disc_cy, disc_r, bar_x, bar_y, bar_area, tip_x, tip_y, tip_val
（坐标均为 ROI 800x800 坐标；缺失为 NaN）"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mjpg_io import Mjpg                                          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
YY, XX = np.mgrid[0:800, 0:800]


def features(f):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    glove = ((hsv[..., 0] >= 85) & (hsv[..., 0] <= 125) & (hsv[..., 1] >= 60))
    gfrac = float(glove[100:700, 100:700].mean())
    nan = float("nan")
    out = [gfrac, nan, nan, nan, nan, nan, nan, nan, nan, nan]
    mk = ((hsv[..., 0] >= 10) & (hsv[..., 0] <= 45) & (hsv[..., 1] >= 30)
          & (hsv[..., 1] <= 180) & (hsv[..., 2] >= 90)).astype(np.uint8)
    mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [c for c in cs if 8000 < cv2.contourArea(c) < 60000]
    if not cs:
        return out
    c = max(cs, key=cv2.contourArea)
    (cx, cy), r = cv2.minEnclosingCircle(c)
    out[1:4] = [cx, cy, r]
    inside = np.hypot(XX - cx, YY - cy) < r * 0.95
    dark = ((hsv[..., 2] < 60) & inside).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(dark)
    best = None
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 300 and (best is None or st[i, cv2.CC_STAT_AREA] > st[best, cv2.CC_STAT_AREA]):
            best = i
    if best is not None:
        out[4:7] = [cen[best][0], cen[best][1], float(st[best, cv2.CC_STAT_AREA])]
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dog = cv2.GaussianBlur(g, (0, 0), 3) - cv2.GaussianBlur(g, (0, 0), 6)
    win = (np.hypot(XX - cx, YY - cy) < 42) & (~cv2.dilate(glove.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool))
    sc = np.where(win, dog, -1e9)
    k = int(np.argmax(sc))
    ty, tx = np.unravel_index(k, sc.shape)
    out[7:10] = [tx, ty, float(dog[ty, tx])]
    return out


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "e_marker"
    m = Mjpg(os.path.join(HERE, "数据", name))
    n = len(m)
    host = np.array([float(r["host_s"]) for r in m.rows])
    rows = []
    for i in range(n):
        rows.append([i, host[i]] + features(m.frame(i)))
        if i % 1000 == 0:
            print(i, "/", n, flush=True)
    np.save(os.path.join(HERE, "数据", name + "_feat.npy"), np.array(rows, dtype=float))
    print("done")
