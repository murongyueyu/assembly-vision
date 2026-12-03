import sys, os, json
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.core.tray_detect import detect_tray
img = cv2.imdecode(np.fromfile(sys.argv[1], np.uint8), 1); c = json.load(open(sys.argv[2]))
cx = np.mean([c[k][0] for k in ('tl', 'tr', 'br', 'bl')]); cy = np.mean([c[k][1] for k in ('tl', 'tr', 'br', 'bl')])
print('真实角点中心 (%.1f,%.1f)' % (cx, cy))
for v in (40, 50, 60, 80, 100, 140):
    for s in (120, 255):
        d = detect_tray(img, v_max=v, s_max=s, min_area_ratio=0.01, aspect_tol=0.35, fill_min=0.55)
        print('v%3d s%3d ok=%s ang=%.2f ctr=%s size=%s' % (v, s, d.ok, d.angle_deg, None if d.center_px is None else (round(d.center_px[0], 1), round(d.center_px[1], 1)), tuple(round(x, 0) for x in d.size_px)))
