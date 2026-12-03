import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.tray_observer import TrayObserver
from assemvision.core.tray_detect import detect_tray
from assemvision.core.segment import Segmenter
wp = load_config('config/workpiece_1280_trial.yaml'); cal = load_config('config/calibration_1280_trial.yaml')
obs = TrayObserver.from_file(wp, cal, 'config/tray_observation_1280_trial.yaml'); seg = Segmenter(wp)
img = cv2.imdecode(np.fromfile(sys.argv[1], np.uint8), 1)
d = detect_tray(img, **obs.settings['outline']); print('detect', d.ok, 'ang', round(d.angle_deg, 2), 'ctr', d.center_px, 'size', d.size_px, d.reason)
print('angle_offsets_deg', obs.settings['matching'].get('angle_offsets_deg'), 'translation_search_mm', obs.settings['matching'].get('translation_search_mm'))
if os.environ.get('OFFS'): obs.settings['matching']['angle_offsets_deg'] = [float(x) for x in os.environ['OFFS'].split(',')]
sg = seg.segment(img, scale=1., mm_per_px=obs.tray.mm_per_px())
o = obs.observe(img, sg.metal_mask, sg.glove_mask, brass_mask=sg.brass_mask).to_dict()
for c in o['candidates']: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()})
print('brass px', int(sg.brass_mask.sum()), 'metal', int(sg.metal_mask.sum()))
os._exit(0)
