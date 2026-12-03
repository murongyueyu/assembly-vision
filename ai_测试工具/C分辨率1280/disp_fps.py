# -*- coding: utf-8 -*-
"""C模块 1280×720 主程序『显示fps vs 识别更新率』实测（Pi 上跑，不改任何仓库文件，全部内存 monkeypatch）。
做法：与 app.py 相同方式起 Pipeline(集成配置)+真实 OpenCV 渲染器(窗口模式)；内存里 ①覆盖 realsense 分辨率
②把 C 模板 image_size 改成当前分辨率以绕过『禁止外推』守卫(★仅测吞吐，识别结果在非640下无意义)。
mode=asis ：界面画面=现行代码行为(识别链处理过的快照帧，随识别更新)
mode=live ：界面画面=相机最新帧(_c_input)，框/文字沿用上一次识别结果(假设的解耦方案，仅内存演示)
输出：get调用数/s(界面循环)、distinct帧/s(真正换新画面)、识别更新率、CPU、温度。
用法: DISPLAY=:0 python disp_fps.py W H MODE UI_FPS SECS [integration_yaml]"""
import sys, os, time, json
sys.path.insert(0, os.getcwd())
import cv2
from assemvision.config import load_config
from assemvision.pipeline import Pipeline
from assemvision.ui import make_renderer
def main():
    W, H, MODE, UIFPS, SECS = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
    integ = sys.argv[6] if len(sys.argv) > 6 else 'config/abcde_integration_pi_performance_candidate.yaml'
    camp = os.environ.get('CAM_YAML', 'config/camera.yaml')
    if os.environ.get('SWITCH'): sys.setswitchinterval(float(os.environ['SWITCH']))   # 仅内存：线程切换间隔
    cam = load_config(camp); wp = load_config(os.environ.get('WP', 'config/workpiece.yaml')); calib = load_config(os.environ.get('CAL', 'config/calibration.yaml'), required=False)
    cam.set('realsense.width', W); cam.set('realsense.height', H)
    pipe = Pipeline(cam, wp, calib, integration_path=os.path.abspath(integ), tray_observer_runtime_path=os.path.abspath('config/tray_observer_runtime.yaml'))
    if (W, H) != (640, 480) and os.environ.get('NO_GUARD_PATCH') != '1':
        pipe.observer.settings['image_size'] = [W, H]          # 仅内存：绕守卫测吞吐
    if os.environ.get('NO_RECOG') == '1':
        pipe._c_process_once = lambda: False      # 仅内存：关识别链，测相机+渲染上限
    rt = pipe.deployment_runtime or {}
    cv2.setNumThreads(int(rt.get('opencv_threads', 0)))
    def cpu():
        v = list(map(int, open('/proc/stat').readline().split()[1:])); return sum(v), v[3] + v[4]
    def tmp(): return float(open('/sys/class/thermal/thermal_zone0/temp').read()) / 1000
    pipe.start(); print('started', pipe.source.name, W, H, MODE, 'ui_fps', UIFPS, 'runtime', rt, flush=True)
    time.sleep(6)
    calls = []; ids = []; proc = set()
    T = {'build': [], 'render': []}
    def get():
        _a = time.time(); st = pipe.build_ui_state(); T['build'].append((time.time() - _a) * 1000)
        snap = getattr(pipe, '_d_snapshot', None)
        if snap is not None and snap[0] is not None: proc.add(snap[0].index)
        idx = snap[0].index if (snap is not None and snap[0] is not None) else -1
        if MODE == 'live':
            item = getattr(pipe, '_c_input', None)
            if item is not None and item[0].left is not None:
                st.frame = item[0].left; idx = item[0].index
        if MODE != 'live':
            item = getattr(pipe, '_c_input', None)
            if item is not None and st.frame is item[0].left: idx = item[0].index   # 真补丁：界面拿到的是相机最新帧
        calls.append(time.time()); ids.append(idx); return st
    r = make_renderer('opencv', window='disp', fullscreen=False, display=(1024, 768), panel_ratio=float(wp.get('ui.panel_ratio', 0.2)),
                      font_path=str(wp.get('ui.font_path', '')), colors=wp.get('ui.colors', None), video_fps=int(wp.get('ui.video_fps', 30)), actions={})
    if rt and hasattr(r, 'cache_unchanged'): r.cache_unchanged = True
    _orig = r.render
    import cProfile, pstats, io
    _prof = cProfile.Profile() if os.environ.get('PROFILE_RENDER') else None
    def _timed(state):
        a = time.time()
        if _prof: _prof.enable()
        out = _orig(state)
        if _prof: _prof.disable()
        T['render'].append((time.time() - a) * 1000)
        return out
    r.render = _timed
    c0 = cpu(); t0 = time.time(); n_target = int(SECS * UIFPS) + 5
    import threading
    def stopper():
        time.sleep(SECS); pipe.sh.quit = True; os._exit_flag = True
    th = threading.Thread(target=stopper, daemon=True); th.start()
    try:
        r.run(get, fps=UIFPS, save_video='', max_frames=int(SECS * UIFPS * 1.2) + 10)
    except Exception as e:
        print('render err', e)
    el = time.time() - t0; c1 = cpu()
    use = [i for i, t in enumerate(calls) if t >= t0 + 2]
    t_use = calls[-1] - calls[use[0]] if use else 1
    d = len(set(ids[use[0]:])) if use else 0
    res = dict(W=W, H=H, mode=MODE, ui_fps_cap=UIFPS, secs=round(el, 1), ui_calls_per_s=round(len(use) / max(t_use, 1e-3), 1),
               distinct_frames_per_s=round(d / max(t_use, 1e-3), 1), recog_frames_per_s=round(len(proc) / max(el - 6 if False else el, 1e-3), 1),
               cpu_pct=round(100 * (1 - (c1[1] - c0[1]) / (c1[0] - c0[0])), 1), temp=tmp(), cam_fps=pipe.sh.stats.get('FPS'))
    res['n_render'] = len(T['render']); res['render_ms_p95'] = round(sorted(T['render'])[int(.95*len(T['render']))],1) if T['render'] else None
    res['build_ms_mean'] = round(sum(T['build']) / max(1, len(T['build'])), 1); res['render_ms_mean'] = round(sum(T['render']) / max(1, len(T['render'])), 1)
    if _prof:
        _s = io.StringIO(); pstats.Stats(_prof, stream=_s).sort_stats('tottime').print_stats(14); print(_s.getvalue()[:3500])
    print('RESULT', json.dumps(res, ensure_ascii=False), flush=True)
    if os.environ.get('ISOLATE'):
        pipe.stop(); time.sleep(1)
        st = pipe.build_ui_state(); import cProfile, pstats, io
        for _ in range(5): _orig(st)
        pr = cProfile.Profile(); a = time.time(); pr.enable()
        for _ in range(100): _orig(st)
        pr.disable(); print('ISOLATED render ms/call', round((time.time() - a) * 10, 1))
        o = io.StringIO(); pstats.Stats(pr, stream=o).sort_stats('tottime').print_stats(12); print(o.getvalue()[:2800])
    else:
        pipe.stop()
    os._exit(0)


if __name__ == '__main__':
    main()