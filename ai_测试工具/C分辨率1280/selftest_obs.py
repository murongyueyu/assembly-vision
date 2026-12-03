import sys, os, json
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.tray_observer import TrayObserver
from assemvision.core.segment import Segmenter
wp = load_config(os.environ.get('WP', 'config/workpiece.yaml')); cal = load_config('config/calibration_1280_trial.yaml')
obs = TrayObserver.from_file(wp, cal, 'config/tray_observation_1280_trial.yaml')
img = cv2.imdecode(np.fromfile(sys.argv[1], np.uint8), 1)
sg = Segmenter(wp).segment(img, scale=1., mm_per_px=obs.tray.mm_per_px())
o = obs.observe(img, sg.metal_mask, sg.glove_mask, brass_mask=sg.brass_mask)
d = o.to_dict(); print('score', round(d['score'], 3), 'margin', round(d['margin'], 3), 'state', d['state'], 'ok', d['orientation_ok'], d['reason'])
for c in d['candidates']: print('  ', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()})
print('metal px', int(sg.metal_mask.sum()), 'brass px', int(sg.brass_mask.sum()), 'mm_per_px', obs.tray.mm_per_px())
os._exit(0)
