import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.tray_observer import TrayObserver
from assemvision.core.segment import Segmenter
wp = load_config('config/workpiece_1280_trial.yaml'); cal = load_config('config/calibration_1280_trial.yaml'); seg = Segmenter(wp)
img = cv2.imdecode(np.fromfile(sys.argv[1], np.uint8), 1)
def run(tag, views=True, excl=True, cover=0):
    ob = TrayObserver.from_file(wp, cal, 'config/tray_observation_1280_trial.yaml')
    if not views: ob.reference_views = []
    ob.settings['matching']['exclude_brass'] = excl
    sg = seg.segment(img, scale=1., mm_per_px=ob.tray.mm_per_px()); bm = sg.brass_mask
    if cover: bm = cv2.dilate(bm, np.ones((cover, cover), np.uint8))
    o = ob.observe(img, sg.metal_mask, sg.glove_mask, brass_mask=bm).to_dict(); c = o['candidates'][0]
    print('%-34s score %.3f margin %.3f vis %.2f theta %.1f state %s' % (tag, o['score'], o['margin'], c['visible_fraction'], c['theta_deg'], o['state'])); ob.close()
run('正式设置(8方向+屏蔽黄铜)')
run('只单参考图', views=False)
run('8方向+不屏蔽黄铜', excl=False)
run('8方向+黄铜掩膜膨胀25px', cover=25)
os._exit(0)
