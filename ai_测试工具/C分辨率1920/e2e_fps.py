# -*- coding: utf-8 -*-
"""主程序端到端处理帧率（Pi 上跑，不改任何仓库文件）：内存里覆盖 realsense 分辨率/scale，启动与 app.py 相同的 Pipeline(集成配置)，
采样 _c_snapshot 的帧号(=被 A/C 链实际处理的帧)变化，另采相机读帧fps(sh.stats['FPS'])、build_ui_state耗时、CPU、温度。
★ 仅测吞吐：像素标定/阈值是 640x480 的，1920 下识别结果无意义(valid 会变 false)，不得当功能验收。
用法: python e2e_fps.py W H SCALE SECS [integration_yaml]"""
import sys, os, time, json
sys.path.insert(0, os.getcwd())
from assemvision.config import load_config
from assemvision.pipeline import Pipeline
W, H, SC, SECS = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
integ = sys.argv[5] if len(sys.argv) > 5 else 'config/abcde_integration_pi_ui6_candidate.yaml'
cam = load_config('config/camera.yaml'); wp = load_config('config/workpiece.yaml'); calib = load_config('config/calibration.yaml', required=False)
cam.set('realsense.width', W); cam.set('realsense.height', H); cam.set('scale.realtime', SC)
pipe = Pipeline(cam, wp, calib, integration_path=os.path.abspath(integ), tray_observer_runtime_path=os.path.abspath('config/tray_observer_runtime.yaml'))
def cpu():
    v = list(map(int, open('/proc/stat').readline().split()[1:])); return sum(v), v[3] + v[4]
def tmp(): return float(open('/sys/class/thermal/thermal_zone0/temp').read()) / 1000
pipe.start(); print('started', pipe.source.name, W, H, SC, flush=True)
time.sleep(8)  # 预热(模型/线程)
seen = set(); first = None; t0 = time.time(); c0 = cpu(); n_ui = 0; ui_ms = []; cam_fps = []; frame_shape = None; valid = 0; samples = 0; reasons = {}
last = time.time()
while time.time() - t0 < SECS:
    snap = getattr(pipe, '_d_snapshot', None) or getattr(pipe, '_c_snapshot', None)
    if snap is not None and snap[0] is not None:
        seen.add(snap[0].index); frame_shape = snap[0].left.shape
        samples += 1
        obs = snap[2]
        if obs is not None and getattr(obs, 'observed_current', False): valid += 1
        r = str(getattr(snap[1], 'reason', snap[1]))[:24]; reasons[r] = reasons.get(r, 0) + 1
    a = time.time(); st = pipe.build_ui_state(); ui_ms.append((time.time() - a) * 1000)
    f = pipe.sh.stats.get('FPS')
    if f: cam_fps.append(float(f))
    time.sleep(0.02)
el = time.time() - t0; c1 = cpu()
res = dict(W=W, H=H, scale=SC, secs=round(el, 1), processed_frames=len(seen), processed_fps=round(len(seen) / el, 2),
           cam_read_fps_mean=round(sum(cam_fps) / len(cam_fps), 1) if cam_fps else None, frame_shape=list(frame_shape) if frame_shape else None,
           build_ui_ms_mean=round(sum(ui_ms) / len(ui_ms), 2), cpu_pct=round(100 * (1 - (c1[1] - c0[1]) / (c1[0] - c0[0])), 1),
           temp=tmp(), observed_current_ratio=round(valid / max(1, samples), 2), reasons=reasons)
print('RESULT', json.dumps(res, ensure_ascii=False), flush=True)
pipe.stop() if hasattr(pipe, 'stop') else None
os._exit(0)
