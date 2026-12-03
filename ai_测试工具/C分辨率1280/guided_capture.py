# -*- coding: utf-8 -*-
"""引导式空盘多方向采集（Pi 桌面窗口，用户在 noVNC 里看和操作）。

流程：实时画面上画出『目标朝向』的料盘整体轮廓（青色）和四个槽的轮廓（四色+名字）；用户把空料盘转到该轮廓、手拿开；
程序用 1280 试验观察器(单参考)实时估位姿，在画面上用黄框显示『当前认出的料盘位置』；
当 ①观察器认出空盘且方向有效 ②当前位姿与目标位姿四角平均误差 < --tol-mm ③连续稳定 --hold 秒（手已拿开、位姿不再动）
就自动采 5 帧原图 + 观察 JSON（与 capture_direction.py 同格式，存 data/probe/res1280_20261203/dirs/dirNN_k.png/.json），
然后自动切到下一个目标朝向。按键：q 退出 / n 跳过当前朝向 / s 立即采集当前朝向。

位姿/方向约定沿用 TrayPose.R：theta>0 为人眼看到的逆时针；本程序的目标角 a 按『顺时针 a 度』给，内部 theta=-a。
用法（Pi 仓库根目录）: DISPLAY=:0 WP=config/workpiece_1280_trial.yaml python guided_capture.py [--angles 45,90,...] [--start 2] [--hold 3]
      离线预览画面: python guided_capture.py --preview out.png --image empty.png --angle 45
"""
import sys, os, json, time, argparse, threading
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from assemvision.config import load_config
from assemvision.core.tray_observer import TrayObserver, capsule_polygon, circle_polygon
from assemvision.core.tray_pose import TrayPose
from assemvision.core.segment import Segmenter

ap = argparse.ArgumentParser()
ap.add_argument('--angles', default='45,90,135,180,225,270,315', help='顺时针目标角（度），逗号分隔')
ap.add_argument('--start', type=int, default=2, help='第一个目标的目录编号（01 已采=0°）')
ap.add_argument('--hold', type=float, default=3.0, help='到位后需连续稳定多少秒')
ap.add_argument('--tol-mm', type=float, default=8.0, help='四角平均误差阈值(mm)')
ap.add_argument('--preview', default='', help='离线：只画一帧叠加图到该文件后退出')
ap.add_argument('--image', default='', help='离线预览用的底图')
ap.add_argument('--angle', type=float, default=45.0)
ap.add_argument('--out', default='data/probe/res1280_20261203/dirs')
args = ap.parse_args()

wp = load_config(os.environ.get('WP', 'config/workpiece_1280_trial.yaml')); cal = load_config('config/calibration_1280_trial.yaml')
OBS_YAML = 'config/tray_observation_1280_trial.yaml'
obs = TrayObserver.from_file(wp, cal, OBS_YAML)
H = np.asarray(cal.get('tray_map.homography'), float)
CORN = np.float64([[0, 0], [160, 0], [160, 160], [0, 160]]); CEN = np.float64([80, 80])
SLOTS = obs.settings['geometry_binding']['slots']
NAMES = {'slot_base': '底座', 'slot_cap': '顶盖', 'slot_column': '立柱', 'slot_wheel': '轮盘'}
COLORS = {'slot_base': (0, 165, 255), 'slot_cap': (255, 0, 255), 'slot_column': (0, 255, 0), 'slot_wheel': (255, 255, 0)}   # BGR
FONT = None
for f in ('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc', 'C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/simhei.ttf'):
    if os.path.exists(f): FONT = f; break
def font(sz): return ImageFont.truetype(FONT, sz) if FONT else ImageFont.load_default()

def pose_cw(a_deg):                                   # 顺时针 a 度，绕料盘中心
    p = TrayPose(theta_deg=-float(a_deg), ok=True); t = CEN - p.R @ CEN; p.tx, p.ty = float(t[0]), float(t[1]); return p
def tf_mm(pose, pts):                                 # canonical mm -> 变换后 mm
    return (pose.R @ np.asarray(pts, float).T).T + np.array([pose.tx, pose.ty])
def to_px(pts_mm):
    q = np.hstack([np.asarray(pts_mm, float), np.ones((len(pts_mm), 1))]) @ H.T; return q[:, :2] / q[:, 2:3]
def quad_err(pa, pb): return float(np.linalg.norm(tf_mm(pa, CORN) - tf_mm(pb, CORN), axis=1).mean())

def slot_polys(pose):
    out = []
    for s in SLOTS:
        c = s['center']
        poly = circle_polygon(c, s['diameter']) if s['type'] == 'circle' else capsule_polygon(c, s['length'], s['width'], s['angle_deg'])
        out.append((s['id'], to_px(tf_mm(pose, poly)), to_px(tf_mm(pose, [c]))[0]))
    return out

def draw(frame, target_pose, cur_pose, lines, bar=0.0, banner=None):
    img = frame.copy()
    cv2.polylines(img, [np.int32(to_px(tf_mm(target_pose, CORN)))], True, (255, 255, 0), 3, cv2.LINE_AA)      # 目标整盘：青
    labels = []
    for sid, poly, ctr in slot_polys(target_pose):
        cv2.polylines(img, [np.int32(poly)], True, COLORS[sid], 2, cv2.LINE_AA); labels.append((NAMES[sid], ctr, COLORS[sid]))
    if cur_pose is not None:
        cv2.polylines(img, [np.int32(to_px(tf_mm(cur_pose, CORN)))], True, (0, 255, 255), 2, cv2.LINE_AA)    # 当前认出：黄
    cv2.rectangle(img, (0, 0), (img.shape[1], 118), (30, 30, 30), -1)
    if bar > 0: cv2.rectangle(img, (20, 106), (20 + int(600 * min(1, bar)), 114), (0, 220, 0), -1)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(pil)
    for (txt, ctr, col) in labels:
        d.text((ctr[0] - 22, ctr[1] - 14), txt, font=font(28), fill=(col[2], col[1], col[0]), stroke_width=2, stroke_fill=(0, 0, 0))
    for i, (txt, col) in enumerate(lines): d.text((20, 6 + 34 * i), txt, font=font(28 if i == 0 else 24), fill=col)
    if banner:
        d.rectangle((0, 330, img.shape[1], 410), fill=(0, 120, 0)); d.text((60, 345), banner, font=font(44), fill=(255, 255, 255))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

if args.preview:
    base = cv2.imdecode(np.fromfile(args.image, np.uint8), 1)
    out = draw(base, pose_cw(args.angle), None, [('第 2/8 方向：把空料盘顺时针转到 %d°（青色轮廓），手拿开' % args.angle, (255, 255, 255)), ('黄框=程序当前认出的料盘位置；对齐后保持不动 3 秒自动采集', (200, 200, 200))], bar=0.4)
    cv2.imencode('.png', out)[1].tofile(args.preview); print('preview ->', args.preview); sys.exit(0)

from assemvision.sources.factory import make_source
seg = Segmenter(wp)
cam = load_config('config/camera_1280_trial.yaml'); src = make_source(cam); src.open(); src.apply_locked_controls()
for _ in range(15): src.read(want_full=False)
os.makedirs(args.out, exist_ok=True)

state = dict(frame=None, idx=-1, res=None, stop=False)
lock = threading.Lock()
def observe_img(img):
    sg = seg.segment(img, scale=1., mm_per_px=obs.tray.mm_per_px())
    o = obs.observe(img, sg.metal_mask, sg.glove_mask, brass_mask=sg.brass_mask).to_dict()
    return o, sg
def worker():
    last = -1
    while not state['stop']:
        with lock: f, i = state['frame'], state['idx']
        if f is None or i == last: time.sleep(0.02); continue
        last = i
        o, _ = observe_img(f); p = o['pose']
        pose = TrayPose(theta_deg=p['theta_deg'], tx=p['tx'], ty=p['ty'], ok=True) if (o['orientation_ok'] and p) else None
        with lock: state['res'] = dict(t=time.time(), idx=i, ok=bool(o['orientation_ok'] and o['state'] == 'empty'), state=o['state'], score=o['score'], pose=pose, reason=o['reason'])
threading.Thread(target=worker, daemon=True).start()

targets = [(args.start + k, float(a)) for k, a in enumerate(args.angles.split(','))]
total = args.start + len(targets) - 1
WIN = 'tray guide'; cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, 1280, 720)
summary = []
def capture(no, a):
    rows = []
    for k in range(5):
        time.sleep(0.25); f = src.read(want_full=False).left.copy()
        cv2.imencode('.png', f)[1].tofile('%s/dir%02d_%d.png' % (args.out, no, k))
        o, sg = observe_img(f)
        rows.append(dict(file='dir%02d_%d.png' % (no, k), target_cw_deg=a, state=o['state'], ok=o['orientation_ok'], score=round(o['score'], 3), margin=round(o['margin'], 3),
                         pose=o['pose'], reason=o['reason'], brass_px=int(sg.brass_mask.sum()), metal_px=int(sg.metal_mask.sum())))
        print('dir%02d' % no, k, o['state'], o['orientation_ok'], 'score', rows[-1]['score'], 'theta', None if not o['pose'] else round(o['pose']['theta_deg'], 1), flush=True)
    json.dump(rows, open('%s/dir%02d.json' % (args.out, no), 'w'), ensure_ascii=False, indent=1, default=str)
    return rows

for no, a in targets:
    tp = pose_cw(a); hold_since = None; last_pose = None; done = False; skip = False
    print('== 目标 dir%02d 顺时针 %.0f°' % (no, a), flush=True)
    while not done and not skip:
        f = src.read(want_full=False)
        if f is None: continue
        frame = f.left
        with lock: state['frame'] = frame.copy(); state['idx'] += 1; r = state['res']
        err, cur = None, None
        if r is not None and time.time() - r['t'] < 1.5 and r['pose'] is not None: cur = r['pose']; err = quad_err(cur, tp)
        good = bool(r and time.time() - r['t'] < 1.5 and r['ok'] and err is not None and err < args.tol_mm)
        if good:
            moved = last_pose is not None and quad_err(cur, last_pose) > 2.0
            if hold_since is None or moved: hold_since = time.time()
            last_pose = cur
        else: hold_since = None; last_pose = None
        prog = 0.0 if hold_since is None else (time.time() - hold_since) / args.hold
        if err is None: hint = '没认出空盘（手/零件在料盘上？或还没转到位）'
        elif not r['ok']: hint = '认到料盘，但判定不是干净的空盘：%s' % (r['reason'] or r['state'])
        elif err >= args.tol_mm: hint = '位置/朝向还差 %.0f mm，继续对准青色轮廓' % err
        else: hint = '到位！手拿开，保持不动…'
        lines = [('第 %d/%d 方向：把空料盘【顺时针】转到 %d°（青色轮廓；槽已标名字），手拿开' % (no, total, a), (255, 255, 255)),
                 ('黄框=程序当前认出的料盘位置；两框重合并保持不动 %.0f 秒自动采集。按键 q退出 n跳过 s立即采' % args.hold, (200, 200, 200)),
                 (hint, (120, 255, 120) if good else (120, 200, 255))]
        cv2.imshow(WIN, draw(frame, tp, cur, lines, bar=prog))
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'): state['stop'] = True; summary.append('quit'); done = skip = True; no = -1
        elif k == ord('n'): skip = True
        elif k == ord('s') or (hold_since is not None and time.time() - hold_since >= args.hold): done = True
    if no == -1: break
    if done:
        cv2.imshow(WIN, draw(frame, tp, cur, [('正在采集 5 帧…请勿动', (255, 255, 255))], bar=1.0)); cv2.waitKey(1)
        rows = capture(no, a); summary.append(dict(dir=no, target_cw_deg=a, ok_frames=sum(1 for x in rows if x['ok'] and x['state'] == 'empty')))
        t0 = time.time()
        while time.time() - t0 < 1.5:
            f = src.read(want_full=False)
            if f is not None: cv2.imshow(WIN, draw(f.left, tp, None, [('已采集 dir%02d ✓ 下一个朝向…' % no, (255, 255, 255))], banner='已采集 ✓  %d° 完成' % a)); cv2.waitKey(1)
    else: summary.append(dict(dir=no, target_cw_deg=a, skipped=True))
json.dump(summary, open(args.out + '/guided_summary.json', 'w'), ensure_ascii=False, indent=1); print('SUMMARY', json.dumps(summary, ensure_ascii=False), flush=True)
state['stop'] = True; src.close(); cv2.destroyAllWindows(); os._exit(0)
