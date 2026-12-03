# -*- coding: utf-8 -*-
"""用 find_tray_corners 的角点，按 calib/c3 --manual 同一数学（左上原点、X右Y下、边长160mm）算 tray_map 单应，
写入另存标定文件（不覆盖正式 calibration.yaml）。在 Pi 上、仓库根目录跑。
用法: python make_c3_from_corners.py corners.json out_calib.yaml ROT   (ROT=料盘相对标准朝向顺时针转了几个90°，见 overlay_slots.py)"""
import sys, os, json
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
c = json.load(open(sys.argv[1])); SIDE = 160.0
mm = np.float64([[0, 0], [SIDE, 0], [SIDE, SIDE], [0, SIDE]]); rot = int(sys.argv[3]) if len(sys.argv) > 3 else 0
q = [c['tl'], c['tr'], c['br'], c['bl']]; q = q[rot:] + q[:rot]; px = np.float64(q)
H, _ = cv2.findHomography(mm, px, 0); H = H / H[2, 2]
det = float(H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]); print('det', round(det, 4), '方向正确' if det > 0 else '★方向异常')
p0 = cv2.perspectiveTransform(np.float64([[[80, 80]]]), H).reshape(2); p1 = cv2.perspectiveTransform(np.float64([[[81, 80]]]), H).reshape(2)
print('GSD mm/px = %.4f' % (1 / np.hypot(*(p1 - p0))))
cal = load_config('config/calibration.yaml', required=False)
cal.set('tray_map.homography', H.tolist()); cal.set('tray_map.scale', 1.0); cal.set('tray_map.on_rectified', False)
cal.set('tray_map.reprojection_rms_px', 0.0); cal.set('meta.c3_1280_trial', dict(image_size=[1280, 720], tray_rot90_cw=rot, corners_px=c, note='find_tray_corners自动取角；4点单应残差恒0，以槽位叠加图目检'))
print('写入', cal.save(sys.argv[2]))
