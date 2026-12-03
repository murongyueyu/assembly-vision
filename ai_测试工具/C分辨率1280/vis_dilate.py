import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.tray_observer import TrayObserver
from assemvision.core.segment import Segmenter
wp = load_config('config/workpiece_1280_trial.yaml'); cal = load_config('config/calibration_1280_trial.yaml'); seg = Segmenter(wp)
full = cv2.imdecode(np.fromfile('data/probe/res1280_20261203/parts_full.png', np.uint8), 1); sf = seg.segment(full, scale=1., mm_per_px=0.4707)
ob = TrayObserver.from_file(wp, cal, 'config/tray_observation_1280_trial.yaml'); print('min_visible_fraction', ob.settings['matching']['min_visible_fraction'])
for d in (7, 15, 25, 31, 41):
    ob.settings['matching']['occlusion_dilate_px'] = d; o = ob.observe(full, sf.metal_mask, sf.glove_mask, brass_mask=sf.brass_mask).to_dict()
    print('dilate %2d (%.1f mm)  可见比例 %.2f  score %.3f margin %.3f state %s' % (d, d * 0.4707, o['candidates'][0]['visible_fraction'], o['score'], o['margin'], o['state']))
os._exit(0)
