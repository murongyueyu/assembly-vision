# -*- coding: utf-8 -*-
"""Pi 上、仓库根目录跑：采当前料盘朝向的 5 帧空盘原图，逐帧用 1280 试验观察器(单参考)估位姿，原图和观察 JSON 存到 dirs/。
用法: WP=config/workpiece_1280_trial.yaml python capture_direction.py NN"""
import sys, os, json, time
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.tray_observer import TrayObserver
from assemvision.core.segment import Segmenter
from assemvision.sources.factory import make_source
tag = sys.argv[1]; target = float(sys.argv[2]) if len(sys.argv) > 2 else None   # 目标=顺时针度数，期望 theta≈-目标(mod 360)
out = 'data/probe/res1280_20261203/dirs'; os.makedirs(out, exist_ok=True)
wp = load_config(os.environ.get('WP', 'config/workpiece_1280_trial.yaml')); cal = load_config('config/calibration_1280_trial.yaml')
obs = TrayObserver.from_file(wp, cal, 'config/tray_observation_1280_trial.yaml'); seg = Segmenter(wp)
cam = load_config('config/camera_1280_trial.yaml'); src = make_source(cam); src.open(); src.apply_locked_controls()
for _ in range(15): src.read(want_full=False)
rows = []
for k in range(5):
    time.sleep(0.25)
    f = src.read(want_full=False); img = f.left.copy()
    cv2.imencode('.png', img)[1].tofile('%s/dir%s_%d.png' % (out, tag, k))
    sg = seg.segment(img, scale=1., mm_per_px=obs.tray.mm_per_px())
    o = obs.observe(img, sg.metal_mask, sg.glove_mask, brass_mask=sg.brass_mask).to_dict()
    rows.append(dict(target_cw_deg=target, file='dir%s_%d.png' % (tag, k), state=o['state'], ok=o['orientation_ok'], score=round(o['score'], 3), margin=round(o['margin'], 3),
                     pose=o['pose'], reason=o['reason'], brass_px=int(sg.brass_mask.sum()), metal_px=int(sg.metal_mask.sum())))
    print(tag, k, ('(期望theta=%.0f)' % ((-target) % 360)) if target is not None else '', rows[-1]['state'], rows[-1]['ok'], 'score', rows[-1]['score'], 'margin', rows[-1]['margin'], 'theta', None if not o['pose'] else round(o['pose']['theta_deg'], 1), 'brass', rows[-1]['brass_px'], flush=True)
json.dump(rows, open('%s/dir%s.json' % (out, tag), 'w'), ensure_ascii=False, indent=1, default=str)
src.close(); os._exit(0)
