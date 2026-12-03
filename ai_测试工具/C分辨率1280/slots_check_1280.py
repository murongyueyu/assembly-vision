# -*- coding: utf-8 -*-
"""measure_slots 在 1280 下因 A 的两遍识别认不出零件而失败；改为直接核对：黄铜掩膜连通域质心→1280单应→tray-mm，
按空间位置就近归到四个槽，与 workpiece 标称槽心比较，并拟合刚体(去位姿)后看残差。仅核对，不写回任何配置。Pi 上仓库根目录跑。"""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.segment import Segmenter
from assemvision.core.roi import TrayMap
wp = load_config('config/workpiece_1280_trial.yaml'); cal = load_config('config/calibration_1280_trial.yaml')
tray = TrayMap(wp, homography=np.asarray(cal.get('tray_map.homography'), float), ref_scale=1.0)
img = cv2.imdecode(np.fromfile('data/probe/res1280_20261203/parts_full.png', np.uint8), 1)
sg = Segmenter(wp).segment(img, scale=1., mm_per_px=tray.mm_per_px(1.0))
m = (sg.brass_mask > 0).astype(np.uint8)
# 只取料盘范围内：像素→mm 后落在 [-15,175]
n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
comps = []
for i in range(1, n):
    if st[i, 4] < 120: continue
    mm = tray.px_to_mm(np.array([[cen[i][0], cen[i][1]]]), 1.0)[0]
    if -15 <= mm[0] <= 175 and -15 <= mm[1] <= 175: comps.append((float(mm[0]), float(mm[1]), int(st[i, 4])))
slots = {str(s.get('part', s.get('id'))): np.array(s['center'], float) for s in wp.get('slots') if s.get('center') is not None}
print('料盘范围内连通域(mm, 面积px):', [(round(a, 1), round(b, 1), c) for a, b, c in comps])
print('标称槽心:', {k: tuple(np.round(v, 1)) for k, v in slots.items()})
# 每个槽取面积加权质心：把最近(<30mm)的连通域合并
meas = {}
for k, c in slots.items():
    near = [(x, y, a) for x, y, a in comps if np.hypot(x - c[0], y - c[1]) < 32]
    if near:
        a = np.array([t[2] for t in near], float); meas[k] = (np.array([sum(t[0] * t[2] for t in near), sum(t[1] * t[2] for t in near)]) / a.sum(), len(near), int(a.sum()))
print('%-10s %5s %6s  %-16s %-16s %s' % ('零件', '块数', '面积', '实测mm', '标称mm', '原始偏差'))
for k in slots:
    if k in meas: v = meas[k][0]; print('%-10s %5d %6d  (%6.1f,%6.1f)   (%6.1f,%6.1f)   %.1f mm' % (k, meas[k][1], meas[k][2], v[0], v[1], slots[k][0], slots[k][1], np.linalg.norm(v - slots[k])))
    else: print('%-10s  没检到' % k)
ks = [k for k in slots if k in meas]
if len(ks) >= 2:
    P = np.array([slots[k] for k in ks]); Q = np.array([meas[k][0] for k in ks]); pc, qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc)); R = Vt.T @ U.T
    if np.linalg.det(R) < 0: Vt[-1] *= -1; R = Vt.T @ U.T
    t = qc - R @ pc; th = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    print('刚体拟合(标称→实测): theta=%+.2f° t=(%+.1f,%+.1f)mm  用%d个零件' % (th, t[0], t[1], len(ks)))
    for k in ks: r = Q[ks.index(k)] - (R @ slots[k] + t); print('  去掉位姿后 %-10s 残差 (%+.1f,%+.1f) = %.1f mm' % (k, r[0], r[1], np.linalg.norm(r)))
    # 零件间相对距离（硬证据）
    for a in range(len(ks)):
        for b in range(a + 1, len(ks)): print('  相对距离 %s→%s 实测 %.1f vs 标称 %.1f mm' % (ks[a], ks[b], np.linalg.norm(Q[a] - Q[b]), np.linalg.norm(P[a] - P[b])))
os._exit(0)
