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
ENAMES = {'slot_base': 'BASE', 'slot_cap': 'CAP', 'slot_column': 'COLUMN', 'slot_wheel': 'WHEEL'}
NAMES = {'slot_base': '底座', 'slot_cap': '顶盖', 'slot_column': '立柱', 'slot_wheel': '轮盘'}
COLORS = {'slot_base': (0, 165, 255), 'slot_cap': (255, 0, 255), 'slot_column': (0, 255, 0), 'slot_wheel': (255, 255, 0)}   # BGR
FONT = None
for f in ('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc', 'C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/simhei.ttf'):
    if os.path.exists(f): FONT = f; break
_FC = {}
def font(sz):                                        # ★ 缓存：每帧重载 10MB 的 ttc 会拖到 1~2 帧/秒
    if sz not in _FC: _FC[sz] = ImageFont.truetype(FONT, sz) if FONT else ImageFont.load_default()
    return _FC[sz]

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

def draw(frame, target_pose, cur_pose, lines, bar=0.0, banner=None, status=0):
    """★ 不画任何文字：只有轮廓 + 顶部一条状态条。status 0=没认出(红) 1=认出但没对准(黄) 2=对准计时中(绿条按进度变长) 3=已采集(整条绿)"""
    img = frame.copy()
    cv2.polylines(img, [np.int32(to_px(tf_mm(target_pose, CORN)))], True, (255, 255, 0), 3, cv2.LINE_AA)      # 目标整盘：青
    for sid, poly, ctr in slot_polys(target_pose):
        cv2.polylines(img, [np.int32(poly)], True, COLORS[sid], 2, cv2.LINE_AA)                              # 槽：四色，无文字
    if cur_pose is not None:
        cv2.polylines(img, [np.int32(to_px(tf_mm(cur_pose, CORN)))], True, (0, 255, 255), 2, cv2.LINE_AA)    # 当前认出：黄
    W = img.shape[1]
    cv2.rectangle(img, (0, 0), (W, 26), (40, 40, 40), -1)
    if status == 0: cv2.rectangle(img, (0, 0), (W, 26), (0, 0, 220), -1)
    elif status == 1: cv2.rectangle(img, (0, 0), (W, 26), (0, 200, 255), -1)
    elif status == 2: cv2.rectangle(img, (0, 0), (int(W * min(1, bar)), 26), (0, 220, 0), -1)
    elif status == 3: cv2.rectangle(img, (0, 0), (W, 26), (0, 220, 0), -1); cv2.rectangle(img, (0, 26), (W, 52), (0, 220, 0), -1)
    return cv2.resize(img, (800, 450), interpolation=cv2.INTER_AREA)

if args.preview:
    base = cv2.imdecode(np.fromfile(args.image, np.uint8), 1)
    out = draw(base, pose_cw(args.angle), None, [('Dir 2/8: rotate tray CLOCKWISE to %d deg (cyan)' % args.angle, (255, 255, 255)), ('yellow = detected tray', (200, 200, 200))], bar=0.4)
    cv2.imencode('.png', out)[1].tofile(args.preview); print('preview ->', args.preview); sys.exit(0)

from assemvision.sources.factory import make_source
seg = Segmenter(wp)
cam = load_config('config/camera_1280_trial.yaml'); src = make_source(cam); src.open(); src.apply_locked_controls()
for _ in range(15): src.read(want_full=False)
os.makedirs(args.out, exist_ok=True)

state = dict(frame=None, idx=-1, res=None, stop=False, nobs=0)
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
        with lock: state['nobs'] += 1; state['res'] = dict(t=time.time(), idx=i, ok=bool(o['orientation_ok'] and o['state'] == 'empty'), state=o['state'], score=o['score'], pose=pose, reason=o['reason'])
threading.Thread(target=worker, daemon=True).start()

targets = [(args.start + k, float(a)) for k, a in enumerate(args.angles.split(','))]
total = args.start + len(targets) - 1
# ★ 显示放独立线程：窗口(Qt/Xwayland+远程桌面截屏)一旦在 Pi 上阻塞，识别与自动采集照常运行，不再被它拖死
_disp = dict(img=None, seq=0); _dlock = threading.Lock()
def set_img(img):
    with _dlock: _disp['img'] = img; _disp['seq'] += 1
def disp_loop():
    WIN = 'tray guide'; cv2.namedWindow(WIN, cv2.WINDOW_NORMAL); cv2.resizeWindow(WIN, 800, 450); last = -1
    while not state['stop']:
        with _dlock: img, seq = _disp['img'], _disp['seq']
        if img is not None and seq != last: cv2.imshow(WIN, img); last = seq
        cv2.waitKey(40)
threading.Thread(target=disp_loop, daemon=True).start()
summary = []
_n = [0, time.time(), 0.0]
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
        if err is None: hint = 'tray not recognized (hand on tray? not in place yet?)'
        elif not r['ok']: hint = 'tray seen but not clean-empty: %s' % r['state']
        elif err >= args.tol_mm: hint = 'off by %.0f mm - match the cyan outline (need < %.0f)' % (err, args.tol_mm)
        else: hint = 'IN PLACE - hands off, keep still'
        lines = [('Dir %d/%d: rotate tray CLOCKWISE to %d deg (cyan), hands off' % (no, total, a), (255, 255, 255)),
                 ('yellow = detected tray; overlap & keep still %.0fs = auto capture.  q quit  n skip  s capture now' % args.hold, (200, 200, 200)),
                 (hint, (120, 255, 120) if good else (120, 200, 255))]
        # ★ 显示限频 ~8fps：Pi 的 vc4 显卡 swiotlb 缓冲区被高频整窗刷新+远程桌面截屏撑满，会让 imshow 永久阻塞（内核日志 swiotlb buffer is full）
        if time.time() - _n[2] > 0.125:
            _n[2] = time.time(); set_img(draw(frame, tp, cur, lines, bar=prog, status=(2 if good else (1 if err is not None else 0))))
        _n[0] += 1
        if time.time() - _n[1] > 3: print('UI %.1f fps | 观察 %.1f/s | err=%s good=%s hold=%.1f' % (_n[0] / (time.time() - _n[1]), state['nobs'] / (time.time() - _n[1]), None if err is None else round(err, 1), good, prog), flush=True); _n[0] = 0; state['nobs'] = 0; _n[1] = time.time()
        if hold_since is not None and time.time() - hold_since >= args.hold: done = True
    if no == -1: break
    if done:
        set_img(draw(frame, tp, cur, [], bar=1.0, status=2))
        rows = capture(no, a); summary.append(dict(dir=no, target_cw_deg=a, ok_frames=sum(1 for x in rows if x['ok'] and x['state'] == 'empty')))
        t0 = time.time()
        while time.time() - t0 < 1.5:
            f = src.read(want_full=False)
            if f is not None: set_img(draw(f.left, tp, None, [], status=3)); time.sleep(0.1)
    else: summary.append(dict(dir=no, target_cw_deg=a, skipped=True))
json.dump(summary, open(args.out + '/guided_summary.json', 'w'), ensure_ascii=False, indent=1); print('SUMMARY', json.dumps(summary, ensure_ascii=False), flush=True)
state['stop'] = True; src.close(); os._exit(0)
