# -*- coding: utf-8 -*-
"""Pi 上、仓库根目录跑：用 dir01..08（各5帧空盘原图）建 8 方向参考图 tray_view_1280_NN.png 并写入试验 yaml 的 reference_views，
然后用全部 40 帧在『正式阈值(min_score 0.40/min_margin 0.15)』下复测。
建参考时（仅此处，内存）把 min_score 放宽到 0.30 以便给 dir06(225°) 这类单参考下略低于0.40的方向估位姿；方向间距(margin)仍须 >=0.15。
与 640 版 build_direction_views.py 同法：逐帧 GaussianBlur(5,1)→按该帧位姿变换到标准坐标→5帧平均。"""
import sys, os, json, hashlib, yaml
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.tray_observer import TrayObserver
from assemvision.core.tray_pose import TrayPose
from assemvision.core.segment import Segmenter
D = 'data/probe/res1280_20261203/dirs'; YML = 'config/tray_observation_1280_trial.yaml'
wp = load_config(os.environ.get('WP', 'config/workpiece_1280_trial.yaml')); cal = load_config('config/calibration_1280_trial.yaml'); seg = Segmenter(wp)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
def rd(path): return cv2.imdecode(np.fromfile(path, np.uint8), 1)
def observe(ob, img):
    sg = seg.segment(img, scale=1., mm_per_px=ob.tray.mm_per_px())
    return ob.observe(img, sg.metal_mask, sg.glove_mask, brass_mask=sg.brass_mask), sg
s = yaml.safe_load(open(YML, encoding='utf-8')); s.pop('reference_views', None)
yaml.dump  # noqa
ob = TrayObserver.from_file(wp, cal, YML); ob.settings['matching']['min_score'] = 0.30
views = []; log = []
for no in range(1, 9):
    imgs, angs, srcs = [], [], []
    for k in range(5):
        f = '%s/dir%02d_%d.png' % (D, no, k); img = rd(f); o, _ = observe(ob, img)
        if not (o.orientation_ok and o.state == 'empty' and o.pose is not None):
            print('dir%02d_%d 无有效位姿: %s score %.3f margin %.3f' % (no, k, o.reason, o.score, o.margin)); continue
        p = o.pose; g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 1)
        imgs.append(ob._warp(g, TrayPose(theta_deg=p.theta_deg, tx=p.tx, ty=p.ty, ok=True))); angs.append(p.theta_deg)
        srcs.append(dict(path=f, sha256=sha(f), pose=dict(theta_deg=p.theta_deg, tx=p.tx, ty=p.ty), score=o.score, margin=o.margin))
    if len(imgs) < 4: print('★ dir%02d 有效帧仅 %d，跳过' % (no, len(imgs))); continue
    a = np.rad2deg(np.arctan2(np.mean(np.sin(np.deg2rad(angs))), np.mean(np.cos(np.deg2rad(angs))))) % 360
    name = 'tray_view_1280_%02d.png' % no; dst = 'config/' + name
    cv2.imencode('.png', np.rint(np.mean(imgs, axis=0)).astype('uint8'))[1].tofile(dst)
    views.append({'image': name, 'theta_deg': float(a), 'sha256': sha(dst)}); json.dump(srcs, open('%s/view_source_%02d.json' % (D, no), 'w'), indent=1)
    print('dir%02d  有效帧 %d/5  theta=%.1f' % (no, len(imgs), a), flush=True)
s['reference_views'] = views
s['basis'] = '2026-12-03 1280x720 trial: eight empty-tray directions (dir01..08, 5 frames each) averaged after per-frame pose; sources in dirs/view_source_NN.json; build used min_score 0.30 (dir06 225deg below 0.40 with single reference). A/B unchanged.'
open(YML, 'w', encoding='utf-8').write('# ★ 1280x720 C模板试验文件（另存），与 calibration_1280_trial.yaml 绑定；不改正式 v2。\n' + yaml.safe_dump(s, allow_unicode=True, sort_keys=False))
print('写入 %d 个方向到 %s' % (len(views), YML))
# 复测：正式阈值 + 8 方向参考
ob2 = TrayObserver.from_file(wp, cal, YML); res = []
for no in range(1, 9):
    row = []
    for k in range(5):
        o, _ = observe(ob2, rd('%s/dir%02d_%d.png' % (D, no, k))); row.append((o.state, o.orientation_ok, round(o.score, 3), round(o.margin, 3), None if o.pose is None else round(o.pose.theta_deg, 1)))
    okn = sum(1 for r in row if r[0] == 'empty' and r[1]); res.append((no, okn))
    print('复测 dir%02d  空盘且方向有效 %d/5  score %s  margin %s  theta %s' % (no, okn, [r[2] for r in row], [r[3] for r in row][:2], row[0][4]), flush=True)
print('RESULT 合计 %d/40' % sum(n for _, n in res)); os._exit(0)
