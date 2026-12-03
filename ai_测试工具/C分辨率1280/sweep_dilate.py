import sys, os, glob
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.tray_observer import TrayObserver
from assemvision.core.segment import Segmenter
wp = load_config('config/workpiece_1280_trial.yaml'); cal = load_config('config/calibration_1280_trial.yaml'); seg = Segmenter(wp)
rd = lambda p: cv2.imdecode(np.fromfile(p, np.uint8), 1)
full = rd('data/probe/res1280_20261203/parts_full.png'); sf = seg.segment(full, scale=1., mm_per_px=0.4707)
empties = [rd('data/probe/res1280_20261203/dirs/dir%02d_0.png' % i) for i in range(1, 9)]; se = [seg.segment(e, scale=1., mm_per_px=0.4707) for e in empties]
for d in (7, 11, 15, 19, 25, 31):
    ob = TrayObserver.from_file(wp, cal, 'config/tray_observation_1280_trial.yaml'); ob.settings['matching']['occlusion_dilate_px'] = d
    o = ob.observe(full, sf.metal_mask, sf.glove_mask, brass_mask=sf.brass_mask).to_dict()
    oks = 0; mins = []
    for e, s in zip(empties, se):
        r = ob.observe(e, s.metal_mask, s.glove_mask, brass_mask=s.brass_mask).to_dict(); oks += int(r['state'] == 'empty' and r['orientation_ok']); mins.append(round(r['score'], 2))
    sl = {k: v.get('state') if isinstance(v, dict) else v for k, v in (o['slots'] or {}).items()}
    print('dilate %2d | 满盘 score %.3f margin %.3f state %-7s %s | 8个空盘 %d/8 minscore %.2f' % (d, o['score'], o['margin'], o['state'], sl, oks, min(mins)), flush=True); ob.close()
os._exit(0)
