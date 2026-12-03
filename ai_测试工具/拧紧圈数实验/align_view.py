# -*- coding: utf-8 -*-
"""机位对位视图（树莓派桌面上运行，cv2 窗口，浏览器远程桌面里看和操作）。

把 2026-10-29 好画面里料盘的位置（黄色）叠在实时画面上，并实时检测当前料盘（绿色），
显示：偏移 dx/dy(px)、旋转角、尺寸比（≈1 说明相机高度没变）。
目标：绿框与黄框重合，偏移<3px、旋转<1°。按 q 退出，s 存一张原图。
控件按 camera.yaml 写入（与主程序相同），不写任何配置文件。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

# 10-29 参考：料盘在 640x480 画面里的矩形（人工读取，误差约±2px）
REF_CENTER = (386.0, 147.5)
REF_SIZE = (234.0, 232.0)
REF_BOX = np.array([[269, 32], [503, 32], [497, 264], [271, 264]], np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.path.expanduser("~/assembly_vision"))
    ap.add_argument("--scale", type=float, default=1.5)
    ap.add_argument("--out", default=os.path.expanduser("~/assembly_vision/data/probe/turncount_20261201"))
    a = ap.parse_args()
    sys.path.insert(0, a.project)
    import cv2
    import pyrealsense2 as rs
    import yaml
    from assemvision.imgio import imwrite_safe

    with open(os.path.join(a.project, "config", "camera.yaml"), encoding="utf-8") as f:
        cam = yaml.safe_load(f)["realsense"]
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    prof = pipe.start(cfg)
    sensor = [s for s in prof.get_device().query_sensors()
              if "rgb" in s.get_info(rs.camera_info.name).lower()][0]
    for k, v in sorted(cam.get("controls", {}).items(), key=lambda kv: not kv[0].startswith("enable_")):
        opt = getattr(rs.option, k, None)
        if opt is not None and sensor.supports(opt):
            sensor.set_option(opt, float(v))
    win = "ALIGN camera (q quit, s save)"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            img = np.asanyarray(pipe.wait_for_frames(3000).get_color_frame().get_data()).copy()
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mask = (hsv[..., 2] < 60).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            msg, color = "no tray found", (0, 0, 255)
            raw = img.copy()
            cv2.polylines(img, [REF_BOX.astype(np.int32)], True, (0, 255, 255), 2)
            cv2.drawMarker(img, (int(REF_CENTER[0]), int(REF_CENTER[1])), (0, 255, 255), cv2.MARKER_CROSS, 16, 1)
            good = [c for c in cs if cv2.contourArea(c) > 20000]
            if good:
                c = max(good, key=cv2.contourArea)
                (cx, cy), (w, h), ang = cv2.minAreaRect(c)
                if w < h:
                    w, h = h, w
                    ang += 90
                ang = ((ang + 45) % 90) - 45          # 归一到 -45..45
                box = cv2.boxPoints(((cx, cy), (w, h), ang)).astype(np.int32)
                cv2.polylines(img, [box], True, (0, 255, 0), 2)
                dx, dy = cx - REF_CENTER[0], cy - REF_CENTER[1]
                sc = np.sqrt(w * h) / np.sqrt(REF_SIZE[0] * REF_SIZE[1])
                ok = abs(dx) < 3 and abs(dy) < 3 and abs(ang) < 1 and abs(sc - 1) < 0.03
                color = (0, 255, 0) if ok else (0, 200, 255)
                msg = "dx %+.0f dy %+.0f rot %+.1f deg scale %.2f %s" % (
                    dx, dy, ang, sc, "OK" if ok else "")
            cv2.rectangle(img, (0, 0), (640, 26), (0, 0, 0), -1)
            cv2.putText(img, msg, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            show = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_LINEAR)
            cv2.imshow(win, show)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("s"):
                p = os.path.join(a.out, "align_%s.png" % time.strftime("%H%M%S"))
                print("保存", p, "成功" if imwrite_safe(p, raw) else "失败", flush=True)
    finally:
        pipe.stop()
        cv2.destroyAllWindows()
        print("camera released", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
