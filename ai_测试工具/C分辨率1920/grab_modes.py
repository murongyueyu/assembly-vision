# -*- coding: utf-8 -*-
"""同机位依次抓 640x480 / 1280x720 / 1920x1080 彩色（固定控件），每档存首帧PNG + 10帧均值PNG + 内参JSON。
用法: python grab_modes.py OUTDIR [tag]"""
import sys, os, json, time
import numpy as np, cv2, pyrealsense2 as rs
out = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else 'a'
os.makedirs(out, exist_ok=True)
meta = {}
for w, h in [(640, 480), (1280, 720), (1920, 1080)]:
    cfg = rs.config(); cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, 30)
    p = rs.pipeline(); pr = p.start(cfg)
    for s in pr.get_device().query_sensors():
        if 'RGB' in s.get_info(rs.camera_info.name):
            for k, v in [('enable_auto_exposure', 0), ('exposure', 126), ('gain', 28), ('enable_auto_white_balance', 0), ('white_balance', 6300),
                         ('brightness', -13), ('contrast', 50), ('gamma', 300), ('saturation', 60), ('sharpness', 100)]:
                try: s.set_option(getattr(rs.option, k), v)
                except Exception as e: print(k, e)
    for _ in range(40): p.wait_for_frames(2000)
    acc = []
    for i in range(10):
        acc.append(np.asanyarray(p.wait_for_frames(2000).get_color_frame().get_data()).astype(np.float32))
    mean = np.mean(acc, 0).astype(np.uint8)
    n = '%s_%dx%d' % (tag, w, h)
    cv2.imwrite(os.path.join(out, n + '_last.png'), acc[-1].astype(np.uint8)); cv2.imwrite(os.path.join(out, n + '_mean10.png'), mean)
    i = pr.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    meta[n] = dict(w=i.width, h=i.height, fx=i.fx, fy=i.fy, ppx=i.ppx, ppy=i.ppy, coeffs=list(i.coeffs))
    p.stop(); time.sleep(1.5)
json.dump(meta, open(os.path.join(out, 'intr_%s.json' % tag), 'w'), indent=1)
print('ok', list(meta))
