# -*- coding: utf-8 -*-
"""在 1280x720 空盘图里自动找黑料盘外角（替代 c3 --manual 手点四角），输出角点 JSON 与叠加图。
用法: python find_tray_corners.py img.png out.json overlay.png"""
import sys, json, cv2, numpy as np
img = cv2.imdecode(np.fromfile(sys.argv[1], np.uint8), 1)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
dark = (hsv[:, :, 2] < 40).astype(np.uint8) * 255      # 黑料盘 V 低；绿幕 V 高
dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
n, lab, st, cen = cv2.connectedComponentsWithStats(dark)
i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); mask = (lab == i).astype(np.uint8)
cnt = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
hull = cv2.convexHull(cnt)
# 用四条边的直线拟合求角：先 minAreaRect 初值，再 approxPolyDP 取四角
peri = cv2.arcLength(hull, True)
for eps in np.linspace(0.01, 0.06, 26):
    ap = cv2.approxPolyDP(hull, eps * peri, True)
    if len(ap) == 4: break
assert len(ap) == 4, 'approx 不是四边形: %d' % len(ap)
P = ap.reshape(4, 2).astype(np.float64)
order = np.argsort(P[:, 1]); top, bot = P[order[:2]], P[order[2:]]
tl, tr = top[np.argsort(top[:, 0])]; bl, br = bot[np.argsort(bot[:, 0])]
res = dict(tl=tl.tolist(), tr=tr.tolist(), br=br.tolist(), bl=bl.tolist(), area_px=int(st[i, cv2.CC_STAT_AREA]),
           sides_px=[float(np.linalg.norm(tr - tl)), float(np.linalg.norm(br - bl)), float(np.linalg.norm(bl - tl)), float(np.linalg.norm(br - tr))])
json.dump(res, open(sys.argv[2], 'w'), indent=1); print(json.dumps(res))
ov = img.copy()
cv2.polylines(ov, [np.int32([tl, tr, br, bl])], True, (0, 0, 255), 1)
for nm, p in zip('TL TR BR BL'.split(), (tl, tr, br, bl)):
    cv2.circle(ov, tuple(int(v) for v in p), 5, (0, 255, 255), 1); cv2.putText(ov, nm, (int(p[0]) + 6, int(p[1]) - 6), 0, 0.5, (0, 255, 255), 1)
x0, y0 = int(min(tl[0], bl[0])) - 40, int(min(tl[1], tr[1])) - 40
cv2.imencode('.png', ov[max(0, y0):y0 + 420, max(0, x0):x0 + 420 + 40])[1].tofile(sys.argv[3])
