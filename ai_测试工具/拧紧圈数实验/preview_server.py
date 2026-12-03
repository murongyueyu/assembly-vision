# -*- coding: utf-8 -*-
"""D435 实时预览（树莓派上运行）：MJPEG over HTTP，只绑定 127.0.0.1，经 SSH 转发到电脑浏览器看。

画面叠加：画面中心十字 + 半径 40/80/120 px 同心圈（摆底座、量像素用），不影响录像。
控件与 record_raw.py 一致（读 camera.yaml）。预览占用相机：录像前必须先停掉本进程。
用法：python preview_server.py [--port 8090] [--seconds 1800]
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.path.expanduser("~/assembly_vision"))
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--seconds", type=float, default=1800)
    ap.add_argument("--no-overlay", action="store_true")
    a = ap.parse_args()
    import cv2
    import pyrealsense2 as rs
    import yaml

    with open(os.path.join(a.project, "config", "camera.yaml"), encoding="utf-8") as f:
        cam = yaml.safe_load(f)["realsense"]
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile = pipe.start(cfg)
    dev = profile.get_device()
    print("USB", dev.get_info(rs.camera_info.usb_type_descriptor), flush=True)
    sensor = [s for s in dev.query_sensors() if "rgb" in s.get_info(rs.camera_info.name).lower()][0]
    for k, v in sorted(cam.get("controls", {}).items(), key=lambda kv: not kv[0].startswith("enable_")):
        opt = getattr(rs.option, k, None)
        if opt is not None and sensor.supports(opt):
            sensor.set_option(opt, float(v))

    latest = {"jpg": b"", "stop": False}

    def grab() -> None:
        t0 = time.time()
        while not latest["stop"] and time.time() - t0 < a.seconds:
            try:
                c = pipe.wait_for_frames(3000).get_color_frame()
            except Exception:
                continue
            img = np.asanyarray(c.get_data()).copy()
            if not a.no_overlay:
                cv2.line(img, (320, 0), (320, 479), (255, 255, 255), 1)
                cv2.line(img, (0, 240), (639, 240), (255, 255, 255), 1)
                for r in (40, 80, 120):
                    cv2.circle(img, (320, 240), r, (0, 255, 255), 1)
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 97])
            if ok:
                latest["jpg"] = jpg.tobytes()
        latest["stop"] = True

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path.startswith("/stream"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                try:
                    while not latest["stop"]:
                        j = latest["jpg"]
                        if j:
                            self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j))
                            self.wfile.write(j + b"\r\n")
                        time.sleep(1 / 20)
                except OSError:
                    pass
            else:
                body = b"<html><body style='margin:0;background:#111'><img src='/stream' style='width:1280px;image-rendering:pixelated'></body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(body)

    th = threading.Thread(target=grab, daemon=True)
    th.start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    srv.timeout = 1
    print("PREVIEW http://127.0.0.1:%d/" % a.port, flush=True)
    try:
        while not latest["stop"]:
            srv.handle_request()
    finally:
        latest["stop"] = True
        th.join(timeout=3)
        pipe.stop()
        print("camera released", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
