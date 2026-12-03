import sys, os, json
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.tray_observer import TrayObserver
from assemvision.core.segment import Segmenter
wp = load_config('config/workpiece_1280_trial.yaml'); cal = load_config('config/calibration_1280_trial.yaml')
obs = TrayObserver.from_file(wp, cal, 'config/tray_observation_1280_trial.yaml'); seg = Segmenter(wp)
for path in sys.argv[1:]:
    img = cv2.imdecode(np.fromfile(path, np.uint8), 1); sg = seg.segment(img, scale=1., mm_per_px=obs.tray.mm_per_px())
    o = obs.observe(img, sg.metal_mask, sg.glove_mask, brass_mask=sg.brass_mask).to_dict()
    print(os.path.basename(path), 'state', o['state'], 'ok', o['orientation_ok'], 'score', round(o['score'], 3), 'margin', round(o['margin'], 3), 'theta', None if not o['pose'] else round(o['pose']['theta_deg'], 1), o['reason'])
    print('   slots', {k: (v if not isinstance(v, dict) else {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a in ('state', 'coverage', 'metal_fraction', 'fraction')}) for k, v in (o['slots'] or {}).items()})
os._exit(0)
