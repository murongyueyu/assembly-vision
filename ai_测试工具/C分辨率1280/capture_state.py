# -*- coding: utf-8 -*-
"""Pi 上仓库根目录跑：采当前料盘状态 5 帧(1280试验配置)，用试验观察器(正式阈值)判整体状态与四槽占用，原图存 states/。
用法: python capture_state.py LABEL [EXPECT_STATE] [EXPECT_OCCUPIED_SLOTS逗号分隔]"""
import sys, os, json, time
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.tray_observer import TrayObserver
from assemvision.core.segment import Segmenter
from assemvision.sources.factory import make_source
tag = sys.argv[1]; exp_state = sys.argv[2] if len(sys.argv) > 2 else None; exp_occ = set(sys.argv[3].split(',')) if len(sys.argv) > 3 and sys.argv[3] else set()
out = 'data/probe/res1280_20261203/states'; os.makedirs(out, exist_ok=True)
wp = load_config('config/workpiece_1280_trial.yaml'); cal = load_config('config/calibration_1280_trial.yaml')
obs = TrayObserver.from_file(wp, cal, 'config/tray_observation_1280_trial.yaml'); seg = Segmenter(wp)
print('occlusion_dilate_px', obs.settings['matching']['occlusion_dilate_px'], 'min_score', obs.settings['matching']['min_score'])
cam = load_config('config/camera_1280_trial.yaml'); src = make_source(cam); src.open(); src.apply_locked_controls()
for _ in range(15): src.read(want_full=False)
rows = []
for k in range(5):
    time.sleep(0.25); img = src.read(want_full=False).left.copy(); cv2.imencode('.png', img)[1].tofile('%s/%s_%d.png' % (out, tag, k))
    sg = seg.segment(img, scale=1., mm_per_px=obs.tray.mm_per_px()); o = obs.observe(img, sg.metal_mask, sg.glove_mask, brass_mask=sg.brass_mask).to_dict()
    sl = {kk: (v.get('state') if isinstance(v, dict) else v) for kk, v in (o['slots'] or {}).items()}
    occ = {kk for kk, v in sl.items() if v == 'occupied'}
    ok = (exp_state is None or o['state'] == exp_state) and (not exp_state or occ == exp_occ)
    rows.append(dict(state=o['state'], score=round(o['score'], 3), margin=round(o['margin'], 3), slots=sl, match_expected=ok))
    print(tag, k, o['state'], 'score', rows[-1]['score'], 'margin', rows[-1]['margin'], sl, '✓' if ok else ('✗ 期望 %s %s' % (exp_state, sorted(exp_occ)) if exp_state else ''), flush=True)
json.dump(rows, open('%s/%s.json' % (out, tag), 'w'), ensure_ascii=False, indent=1)
print('SUMMARY %s: %d/5 符合期望' % (tag, sum(r['match_expected'] for r in rows))); src.close(); os._exit(0)
