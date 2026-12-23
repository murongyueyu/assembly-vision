# -*- coding: utf-8 -*-
"""只测界面渲染器：用相机真帧(不同分辨率)喂 UIState，看 renderer.run 实际刷新fps。不走识别链，不改仓库。
用法: DISPLAY=:0 python render_fps.py W H [display WxH] [ui_fps]"""
import sys, os, time, json
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.ui import make_renderer
from assemvision.ui.base import UIState
W, H = int(sys.argv[1]), int(sys.argv[2]); dw, dh = map(int, (sys.argv[3] if len(sys.argv) > 3 else '1024x768').split('x'))
fps = int(sys.argv[4]) if len(sys.argv) > 4 else 30
wp = load_config('config/workpiece.yaml')
img = cv2.imdecode(np.fromfile('data/probe/res1920_20261203/img/a_%dx%d_last.png' % (W, H), np.uint8), 1)
n = [0]; t = []
def get():
    n[0] += 1; t.append(time.time())
    st = UIState(source_name='probe'); st.frame = img.copy(); st.title = 'render probe'; st.detail = ['%d' % n[0]]; st.stats = {'n': n[0]}
    return st
r = make_renderer('opencv', window='probe', fullscreen=False, display=(dw, dh), panel_ratio=float(wp.get('ui.panel_ratio', 0.2)),
                  font_path=str(wp.get('ui.font_path', '')), colors=wp.get('ui.colors', None), video_fps=30, actions={})
r.run(get, fps=fps, save_video='', max_frames=150)
d = np.diff(t[10:]) if len(t) > 12 else np.array([1])
print('RESULT', json.dumps(dict(frame=[W, H], display=[dw, dh], target_fps=fps, get_calls=len(t), fps=round(1 / float(np.mean(d)), 1), interval_ms_p95=round(float(np.percentile(d, 95)) * 1000, 1))))
