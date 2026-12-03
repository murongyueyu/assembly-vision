# -*- coding: utf-8 -*-
"""D435 彩色原始帧录像（树莓派上运行，录像时不做任何识别）。

输出到 --out 目录：
  <name>.yuyv        逐帧拼接的 YUY2 原始字节（每帧 width*height*2）
  <name>.frames.csv  每帧：序号, SDK 帧号, SDK 时间戳 ms, 本机单调时钟 s
  <name>.meta.json   设备/内参/控件回读/帧率与丢帧统计
  <name>.first.png   首帧预览
停止方式：到 --seconds 上限，或输出目录里出现文件 STOP_<name>。
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.path.expanduser("~/assembly_vision"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--warmup", type=int, default=45, help="开流后丢弃的帧数")
    ap.add_argument("--buffer-mb", type=int, default=700, help="内存缓冲上限")
    ap.add_argument("--allow-usb2", action="store_true",
                    help="USB 非 3.x 时仍录像（须在报告里注明，丢帧以统计为准）")
    a = ap.parse_args()

    # 只读复用主程序的配置与中文安全读写，不改任何主程序文件
    sys.path.insert(0, a.project)
    import cv2
    import pyrealsense2 as rs
    import yaml
    from assemvision.imgio import imwrite_safe

    with open(os.path.join(a.project, "config", "camera.yaml"), encoding="utf-8") as f:
        cam = yaml.safe_load(f)["realsense"]
    w, h, fps = 640, 480, 30
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, a.name)
    stop_file = os.path.join(a.out, "STOP_" + a.name)
    if os.path.exists(base + ".yuyv"):
        print("已存在同名录像，拒绝覆盖：", base)
        return 2
    if os.path.exists(stop_file):
        os.remove(stop_file)

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, w, h, rs.format.yuyv, fps)
    profile = pipe.start(cfg)
    try:
        dev = profile.get_device()
        usb = dev.get_info(rs.camera_info.usb_type_descriptor)
        if not usb.startswith("3") and not a.allow_usb2:
            print("USB 链路不是 3.x：", usb)
            return 3
        sensor = [s for s in dev.query_sensors()
                  if "rgb" in s.get_info(rs.camera_info.name).lower()][0]
        controls = {}
        # 与主程序一致：先关自动开关，再写具体数值
        for k, v in sorted(cam.get("controls", {}).items(),
                           key=lambda kv: not kv[0].startswith("enable_")):
            opt = getattr(rs.option, k, None)
            if opt is not None and sensor.supports(opt):
                sensor.set_option(opt, float(v))
                controls[k] = sensor.get_option(opt)
        it = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        for _ in range(a.warmup):
            pipe.wait_for_frames(3000)

        q: "queue.Queue" = queue.Queue(maxsize=max(10, a.buffer_mb * 1024 * 1024 // (w * h * 2)))
        state = {"written": 0, "error": ""}

        def writer() -> None:
            try:
                with open(base + ".yuyv", "wb") as out:
                    while True:
                        item = q.get()
                        if item is None:
                            break
                        out.write(item)
                        state["written"] += 1
            except OSError as e:
                state["error"] = str(e)

        th = threading.Thread(target=writer)
        th.start()
        rows, overflow, qmax, first = [], 0, 0, None
        t0 = time.monotonic()
        print("RECORDING", a.name, flush=True)
        try:
            while time.monotonic() - t0 < a.seconds and not os.path.exists(stop_file):
                c = pipe.wait_for_frames(3000).get_color_frame()
                if not c:
                    continue
                now = time.monotonic()
                data = bytes(c.get_data())          # 立即拷贝，尽快归还 SDK 帧池
                if first is None:
                    first = data
                try:
                    q.put_nowait(data)
                except queue.Full:
                    overflow += 1                    # 写盘跟不上，如实计入丢帧
                    continue
                qmax = max(qmax, q.qsize())
                rows.append((len(rows), c.get_frame_number(), c.get_timestamp(), now - t0))
                if state["error"]:
                    break
        finally:
            q.put(None)
            th.join()
        ts_domain = str(c.get_frame_timestamp_domain())
    finally:
        pipe.stop()

    with open(base + ".frames.csv", "w", encoding="utf-8") as f:
        f.write("index,frame_number,timestamp_ms,host_s\n")
        for r in rows:
            f.write("%d,%d,%.3f,%.6f\n" % r)
    arr = np.array(rows, dtype=float)
    gaps = np.diff(arr[:, 1]) if len(arr) > 1 else np.array([])
    dt = np.diff(arr[:, 2]) if len(arr) > 1 else np.array([])
    span = (arr[-1, 2] - arr[0, 2]) / 1000 if len(arr) > 1 else 0
    meta = dict(
        name=a.name, width=w, height=h, requested_fps=fps, format="yuyv",
        usb=usb, serial=dev.get_info(rs.camera_info.serial_number),
        intrinsics=dict(fx=it.fx, fy=it.fy, ppx=it.ppx, ppy=it.ppy),
        controls=controls, timestamp_domain=ts_domain,
        frames_saved=state["written"], duration_s=span,
        actual_fps=(len(arr) - 1) / span if span else 0,
        dropped_total=int(np.sum(gaps - 1)) if len(gaps) else 0,
        dropped_by_buffer_full=overflow, queue_max=qmax,
        max_interval_ms=float(dt.max()) if len(dt) else 0,
        write_error=state["error"])
    with open(base + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    if first is not None:
        yuy = np.frombuffer(first, np.uint8).reshape(h, w, 2)
        ok = imwrite_safe(base + ".first.png", cv2.cvtColor(yuy, cv2.COLOR_YUV2BGR_YUY2))
        print("首帧预览保存", "成功" if ok else "失败")
    print(json.dumps(meta, ensure_ascii=False))
    return 0 if not state["error"] else 1


if __name__ == "__main__":
    sys.exit(main())
