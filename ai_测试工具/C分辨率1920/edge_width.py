# -*- coding: utf-8 -*-
"""量底座圆盘(黄铜/绿垫)边缘 10-90% 宽度，px 与 mm。圆盘实径按 DISC_MM 自标定 mm/px(各分辨率自洽)。
用法: python edge_width.py IMG_DIR TAG [DISC_MM=49]"""
import sys, os, json, glob
import numpy as np, cv2
d, tag = sys.argv[1], sys.argv[2]; DISC = float(sys.argv[3]) if len(sys.argv) > 3 else 49.0
res = {}
for w, h in [(640, 480), (1280, 720), (1920, 1080)]:
    for kind in ('mean10', 'last'):
        f = os.path.join(d, '%s_%dx%d_%s.png' % (tag, w, h, kind))
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        # 黄铜: 与绿垫区分，用 H<45 且 S>40
        m = ((hsv[..., 0] < 40) & (hsv[..., 1] > 40) & (hsv[..., 2] > 60)).astype(np.uint8)
        # 圆盘在画面中部: 只取中心区域内最大连通域
        m[:, :int(w * 0.15)] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); area = st[k, cv2.CC_STAT_AREA]
        cx, cy = cen[k]; r0 = np.sqrt(area / np.pi)
        mm_px = DISC / (2 * r0)  # 自标定
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), 0.0001) if False else g
        R = int(r0 * 1.5); nang = 360
        pol = cv2.warpPolar(g, (R * 4, nang), (cx, cy), R, cv2.WARP_POLAR_LINEAR | cv2.INTER_LINEAR)  # 行=角, 列=半径(0..R, 4倍采样)
        rr = np.arange(R * 4) / 4.0
        widths = []
        for a in range(nang):
            p = pol[a]
            inn = p[(rr > r0 * 0.55) & (rr < r0 * 0.85)]; out = p[(rr > r0 * 1.15) & (rr < r0 * 1.4)]
            lo, hi = np.median(out), np.median(inn)
            if abs(hi - lo) < 25: continue
            win = (rr > r0 * 0.8) & (rr < r0 * 1.2)
            q = (p[win] - lo) / (hi - lo); x = rr[win]
            # 平滑后找 90%->10% 的交点(从内向外单调下降假设)
            q = np.convolve(q, np.ones(5) / 5, mode='same')
            try:
                i90 = np.where(q < 0.9)[0][0]; i10 = np.where(q < 0.1)[0][0]
                if i10 > i90: widths.append(x[i10] - x[i90])
            except IndexError: pass
        widths = np.array(widths)
        res['%dx%d_%s' % (w, h, kind)] = dict(disc_r_px=round(float(r0), 2), mm_per_px=round(float(mm_px), 4), n_angles=int(len(widths)),
            width_px_med=round(float(np.median(widths)), 2), width_px_iqr=[round(float(np.percentile(widths, 25)), 2), round(float(np.percentile(widths, 75)), 2)],
            width_mm_med=round(float(np.median(widths) * mm_px), 3))
        print('%dx%d %s' % (w, h, kind), res['%dx%d_%s' % (w, h, kind)])
json.dump(res, open(os.path.join(d, 'edge_width_%s.json' % tag), 'w'), indent=1, ensure_ascii=False)
