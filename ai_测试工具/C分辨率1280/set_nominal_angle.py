import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.tray_detect import detect_tray
wp = load_config('config/workpiece.yaml')
print('正式 workpiece nominal_angle_deg =', wp.get('tray_detect.nominal_angle_deg'))
img = cv2.imdecode(np.fromfile(sys.argv[1], np.uint8), 1)
det = detect_tray(img, **load_config('config/tray_observation_1280_trial.yaml').data['outline'])
print('1280 参考图 detect:', det.ok, 'angle', round(det.angle_deg, 3), 'center', det.center_px, 'size', det.size_px, det.reason)
wp.set('tray_detect.nominal_angle_deg', float(det.angle_deg))
print('写入', wp.save('config/workpiece_1280_trial.yaml'))
os._exit(0)
