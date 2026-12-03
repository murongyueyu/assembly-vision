# -*- coding: utf-8 -*-
"""在 Pi 上、仓库根目录跑：用 1280 空盘图建 C 模板试验文件（另存，不碰正式 tray_observation_v2.yaml），并在当前空盘上试观察一帧。
产物: config/tray_observation_reference_1280.png、config/tray_observation_1280_trial.yaml（暂无 reference_views）。
用法: python build_trial_template.py empty_1280_a.png"""
import sys, os, shutil, hashlib, yaml, json
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.tray_observer import TrayObserver, geometry_binding
from assemvision.core.segment import Segmenter
from assemvision.sources.factory import make_source
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
wp = load_config(os.environ.get('WP', 'config/workpiece.yaml')); cal = load_config('config/calibration_1280_trial.yaml')
img = sys.argv[1]; ref = 'config/tray_observation_reference_1280.png'
s = yaml.safe_load(open('config/tray_observation_v2.yaml', encoding='utf-8'))
s['geometry_binding'] = geometry_binding(wp, cal)
from assemvision.core.tray_pose import TrayPose
# ★ 参考图=空盘原图 → GaussianBlur(5,5,1) → 以单位位姿变换到 160x160 标准料盘坐标（已用640旧数据复现现有参考图，差0.0）
ob0 = TrayObserver(wp, cal, s, np.zeros((160, 160), np.uint8))
g = cv2.GaussianBlur(cv2.cvtColor(cv2.imdecode(np.fromfile(img, np.uint8), 1), cv2.COLOR_BGR2GRAY), (5, 5), 1)
w = ob0._warp(g, TrayPose(theta_deg=0., tx=0., ty=0., ok=True)); cv2.imencode('.png', cv2.cvtColor(w, cv2.COLOR_GRAY2BGR))[1].tofile(ref); ob0.close()
s['reference_image'] = os.path.basename(ref); s['reference_sha256'] = sha(ref)
s['reference_source'] = img; s['reference_source_sha256'] = sha(img)
s['image_size'] = [1280, 720]; s['geometry_binding'] = geometry_binding(wp, cal)
s.pop('reference_views', None); s['basis'] = '2026-12-03 1280x720 trial: single empty reference only (no 8-direction views yet).'
out = 'config/tray_observation_1280_trial.yaml'
open(out, 'w', encoding='utf-8').write('# ★ 1280x720 C模板试验文件（另存），与 calibration_1280_trial.yaml 绑定；不改正式 v2。\n' + yaml.safe_dump(s, allow_unicode=True, sort_keys=False))
obs = TrayObserver.from_file(wp, cal, out); print('observer ok; ppm', obs.ppm)
cam = load_config('config/camera_1280_trial.yaml'); src = make_source(cam); src.open(); src.apply_locked_controls()
for _ in range(15): f = src.read(want_full=False)
seg = Segmenter(wp); sg = seg.segment(f.left, scale=1., mm_per_px=obs.tray.mm_per_px())
o = obs.observe(f.left, sg.metal_mask, sg.glove_mask, brass_mask=sg.brass_mask)
print(json.dumps({k: (v if not isinstance(v, (dict, list)) or len(str(v)) < 300 else str(v)[:300]) for k, v in o.to_dict().items()}, ensure_ascii=False, default=str)[:1800])
src.close(); os._exit(0)
