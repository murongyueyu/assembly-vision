# -*- coding: utf-8 -*-
"""把 tray_observation_v2 的槽位按角点→单应投到空盘图上，检查对齐。用法: overlay_slots.py img corners.json obs.yaml out.png ROT
ROT=料盘相对标准朝向顺时针转了几个90°(0..3)：标准TL角在图像里对应 [tl,tr,br,bl] 循环移位。"""
import sys, yaml, json, numpy as np, cv2
img = cv2.imdecode(np.fromfile(sys.argv[1], np.uint8), 1); c = json.load(open(sys.argv[2])); obs = yaml.safe_load(open(sys.argv[3], encoding='utf-8')); rot = int(sys.argv[5])
quad = [c['tl'], c['tr'], c['br'], c['bl']]; quad = quad[rot:] + quad[:rot]       # rot=1: 标准TL=图像TR
H, _ = cv2.findHomography(np.float64([[0, 0], [160, 0], [160, 160], [0, 160]]), np.float64(quad), 0); H /= H[2, 2]
def P(x, y): p = H @ np.array([x, y, 1.]); return p[:2] / p[2]
for s in obs['geometry_binding']['slots']:
    cx, cy = s['center']
    if s['type'] == 'circle': pts = [P(cx + s['diameter'] / 2 * np.cos(t), cy + s['diameter'] / 2 * np.sin(t)) for t in np.linspace(0, 6.283, 60)]
    else:
        L, W, a = s['length'], s['width'], np.deg2rad(s['angle_deg']); u = np.array([np.cos(a), np.sin(a)]); v = np.array([-np.sin(a), np.cos(a)])
        pts = [P(*(np.array([cx, cy]) + sx * L / 2 * u + sy * W / 2 * v)) for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    cv2.polylines(img, [np.int32(pts)], True, (0, 0, 255), 1); cv2.putText(img, s['id'][5:], tuple(int(v) for v in P(cx, cy)), 0, .5, (0, 255, 255), 1)
cv2.imencode('.png', img[60:480, 480:940])[1].tofile(sys.argv[4])
