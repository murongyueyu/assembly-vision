# -*- coding: utf-8 -*-
"""C模块 分辨率/帧率只读探针（Pi 上跑）。不改任何配置，不碰主程序。
用法: python fps_probe.py OUTDIR [秒数]
每个模式: 彩色WxH@30 [+ 深度dw x dh 对齐到彩色]，测 裸读fps、丢帧(frame_number跳号)、超时、CPU%、温度。
控件沿用 camera.yaml 的固定值(AE/AWB关,exposure126,gain28,WB6300)，避免自动曝光拖帧率。
"""
import sys, os, time, json
import numpy as np
import pyrealsense2 as rs

out = sys.argv[1]; DUR = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0
os.makedirs(out, exist_ok=True)

def cpu_times():
    v = list(map(int, open('/proc/stat').readline().split()[1:]))
    return sum(v), v[3] + v[4]
def temp():
    try: return float(open('/sys/class/thermal/thermal_zone0/temp').read()) / 1000
    except Exception: return None
def throttled():
    try:
        import subprocess
        return subprocess.check_output(['vcgencmd', 'get_throttled']).decode().strip()
    except Exception: return '?'

def apply_controls(prof):
    dev = prof.get_device()
    for s in dev.query_sensors():
        n = s.get_info(rs.camera_info.name)
        if 'RGB' in n:
            for k, v in [('enable_auto_exposure', 0), ('exposure', 126), ('gain', 28),
                         ('enable_auto_white_balance', 0), ('white_balance', 6300)]:
                try: s.set_option(getattr(rs.option, k), v)
                except Exception as e: print('  ctrl', k, e)

def run(cw, ch, depth=None, fps=30, align=False, post=False):
    name = 'color%dx%d' % (cw, ch) + ('+depth%dx%d%s' % (depth[0], depth[1], '_aligned' if align else '') if depth else '')
    cfg = rs.config(); cfg.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, fps)
    if depth: cfg.enable_stream(rs.stream.depth, depth[0], depth[1], rs.format.z16, fps)
    pipe = rs.pipeline(); res = dict(mode=name)
    try:
        prof = pipe.start(cfg)
    except Exception as e:
        res['error'] = str(e); print(name, 'FAIL', e); return res
    apply_controls(prof)
    al = rs.align(rs.stream.color) if align else None
    pc = rs.pointcloud() if (align and post) else None
    res['usb'] = prof.get_device().get_info(rs.camera_info.usb_type_descriptor)
    for _ in range(20):
        try: pipe.wait_for_frames(2000)
        except Exception: pass
    t0 = time.time(); c0 = cpu_times(); tp0 = temp()
    n = 0; timeouts = 0; fn_prev = None; drops = 0; ts = []; proc = []; shape = None; dshape = None
    while time.time() - t0 < DUR:
        try: fs = pipe.wait_for_frames(1000)
        except Exception: timeouts += 1; continue
        a = time.time()
        if al is not None: fs = al.process(fs)
        c = fs.get_color_frame()
        if not c: continue
        img = np.asanyarray(c.get_data()); shape = img.shape
        if depth and fs.get_depth_frame():
            d = fs.get_depth_frame(); dshape = np.asanyarray(d.get_data()).shape
            if pc is not None:
                p = pc.calculate(d); np.asanyarray(p.get_vertices()).view(np.float32)
        proc.append((time.time() - a) * 1000)
        fn = c.get_frame_number()
        if fn_prev is not None and fn > fn_prev + 1: drops += fn - fn_prev - 1
        fn_prev = fn; n += 1; ts.append(time.time())
    el = time.time() - t0; c1 = cpu_times(); tp1 = temp()
    tot = c1[0] - c0[0]; idle = c1[1] - c0[1]
    res.update(frames=n, secs=round(el, 2), fps=round(n / el, 2), timeouts=timeouts, sdk_frame_gaps=int(drops),
               cpu_pct=round(100 * (1 - idle / tot), 1) if tot else None, temp_start=tp0, temp_end=tp1,
               throttled=throttled(), color_shape=list(shape) if shape else None,
               depth_shape_after=list(dshape) if dshape else None,
               proc_ms_mean=round(float(np.mean(proc)), 2) if proc else None,
               proc_ms_p95=round(float(np.percentile(proc, 95)), 2) if proc else None)
    if len(ts) > 2:
        dt = np.diff(ts) * 1000; res['interval_ms_p95'] = round(float(np.percentile(dt, 95)), 1); res['interval_ms_max'] = round(float(dt.max()), 1)
    try:
        st = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        res['color_intr'] = dict(w=st.width, h=st.height, fx=st.fx, fy=st.fy, ppx=st.ppx, ppy=st.ppy)
        if depth:
            ds = prof.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
            res['depth_native_intr'] = dict(w=ds.width, h=ds.height, fx=ds.fx, fy=ds.fy, ppx=ds.ppx, ppy=ds.ppy)
    except Exception as e: res['intr_err'] = str(e)
    pipe.stop(); print(json.dumps(res, ensure_ascii=False)); time.sleep(2.0)
    return res

modes = [dict(cw=640, ch=480), dict(cw=1280, ch=720), dict(cw=1920, ch=1080),
         dict(cw=640, ch=480, depth=(640, 480), align=True),
         dict(cw=1280, ch=720, depth=(1280, 720), align=True),
         dict(cw=1920, ch=1080, depth=(1280, 720), align=True),
         dict(cw=1920, ch=1080, depth=(848, 480), align=True),
         dict(cw=1920, ch=1080, depth=(1280, 720), align=True, post=True)]
allres = [run(**m) for m in modes]
json.dump(allres, open(os.path.join(out, 'fps_probe.json'), 'w'), ensure_ascii=False, indent=1)
