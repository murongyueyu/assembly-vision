# -*- coding: utf-8 -*-
"""D435 1920x1080@30 彩色录像：只存底座附近的裁剪区（树莓派上运行，录像时不做任何识别）。

为什么裁剪：1080p 原始帧 124MB/s，Pi 的 SD 卡只能写约 27MB/s，整帧存不下；底座固定不动，
只需存它附近的 ROI（默认 ROI 是画面中心 800x800，可用 --roi x,y,w,h 改，1080p 坐标）。
存法：ROI 逐帧 JPEG(质量 --q，默认 95) 顺序拼进 <name>.mjpg，<name>.frames.csv 记录
  index,frame_number,timestamp_ms,host_s,offset,length；<name>.meta.json 记录帧率/丢帧/内参/控件。
同时存一张整幅首帧 <name>.full_first.png 供事后核对机位。
停止：到 --seconds 或输出目录出现文件 STOP_<name>。控件按 camera.yaml（同主程序），不写任何配置。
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.path.expanduser("~/assembly_vision"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--roi", default="560,140,800,800", help="x,y,w,h（1920x1080 坐标）")
    ap.add_argument("--q", type=int, default=95)
    ap.add_argument("--warmup", type=int, default=45)
    ap.add_argument("--size", default="1920x1080")
    a = ap.parse_args()
    sys.path.insert(0, a.project)
    import cv2
    import pyrealsense2 as rs
    import yaml
    from assemvision.imgio import imwrite_safe

    W, H = [int(v) for v in a.size.split("x")]
    rx, ry, rw, rh = [int(v) for v in a.roi.split(",")]
    with open(os.path.join(a.project, "config", "camera.yaml"), encoding="utf-8") as f:
        cam = yaml.safe_load(f)["realsense"]
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, a.name)
    stop_file = os.path.join(a.out, "STOP_" + a.name)
    if os.path.exists(base + ".mjpg"):
        print("已存在同名录像，拒绝覆盖：", base)
        return 2
    if os.path.exists(stop_file):
        os.remove(stop_file)

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, 30)
    prof = pipe.start(cfg)
    dev = prof.get_device()
    usb = dev.get_info(rs.camera_info.usb_type_descriptor)
    if not usb.startswith("3"):
        print("USB 链路不是 3.x：", usb)
        pipe.stop()
        return 3
    sensor = [s for s in dev.query_sensors() if "rgb" in s.get_info(rs.camera_info.name).lower()][0]
    controls = {}
    for k, v in sorted(cam.get("controls", {}).items(), key=lambda kv: not kv[0].startswith("enable_")):
        opt = getattr(rs.option, k, None)
        if opt is not None and sensor.supports(opt):
            sensor.set_option(opt, float(v))
            controls[k] = sensor.get_option(opt)
    it = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    for _ in range(a.warmup):
        pipe.wait_for_frames(3000)

    inq: "queue.Queue" = queue.Queue(maxsize=90)          # 约 3 秒的 ROI 缓冲
    outq: "queue.Queue" = queue.Queue()
    results = {}
    state = {"written": 0, "error": "", "enc_done": 0}
    nworkers = 3

    def encoder() -> None:
        while True:
            item = inq.get()
            if item is None:
                outq.put(("done", None, None))
                return
            idx, roi = item
            ok, buf = cv2.imencode(".jpg", roi, [cv2.IMWRITE_JPEG_QUALITY, a.q])
            outq.put((idx, buf.tobytes() if ok else b"", None))

    def writer() -> None:
        pending, nxt, done = {}, 0, 0
        offs = {}
        try:
            with open(base + ".mjpg", "wb") as out:
                while done < nworkers or pending:
                    if nxt in pending:
                        data = pending.pop(nxt)
                        offs[nxt] = (out.tell(), len(data))
                        out.write(data)
                        nxt += 1
                        state["written"] += 1
                        continue
                    idx, data, _ = outq.get()
                    if idx == "done":
                        done += 1
                        continue
                    pending[idx] = data
                    if done >= nworkers and not pending:
                        break
        except OSError as e:
            state["error"] = str(e)
        results["offs"] = offs

    encs = [threading.Thread(target=encoder) for _ in range(nworkers)]
    wt = threading.Thread(target=writer)
    for t in encs:
        t.start()
    wt.start()

    rows, overflow, first = [], 0, None
    t0 = time.monotonic()
    print("RECORDING", a.name, flush=True)
    try:
        while time.monotonic() - t0 < a.seconds and not os.path.exists(stop_file):
            try:
                c = pipe.wait_for_frames(3000).get_color_frame()
            except Exception as e:                       # noqa: BLE001
                print("取帧超时", str(e)[:50], flush=True)
                continue
            now = time.monotonic()
            img = np.asanyarray(c.get_data())
            if first is None:
                first = img.copy()
            roi = img[ry:ry + rh, rx:rx + rw].copy()
            idx = len(rows)
            try:
                inq.put_nowait((idx, roi))
            except queue.Full:
                overflow += 1
                continue
            rows.append((idx, c.get_frame_number(), c.get_timestamp(), now - t0))
            if state["error"]:
                break
    finally:
        for _ in range(nworkers):
            inq.put(None)
        for t in encs:
            t.join()
        wt.join()
        pipe.stop()

    offs = results.get("offs", {})
    with open(base + ".frames.csv", "w", encoding="utf-8") as f:
        f.write("index,frame_number,timestamp_ms,host_s,offset,length\n")
        for r in rows:
            o = offs.get(r[0], (-1, 0))
            f.write("%d,%d,%.3f,%.6f,%d,%d\n" % (*r, *o))
    arr = np.array(rows, dtype=float)
    gaps = np.diff(arr[:, 1]) if len(arr) > 1 else np.array([])
    dt = np.diff(arr[:, 2]) if len(arr) > 1 else np.array([])
    span = (arr[-1, 2] - arr[0, 2]) / 1000 if len(arr) > 1 else 0
    meta = dict(name=a.name, size=[W, H], roi=[rx, ry, rw, rh], jpeg_q=a.q, usb=usb,
                serial=dev.get_info(rs.camera_info.serial_number),
                intrinsics=dict(fx=it.fx, fy=it.fy, ppx=it.ppx, ppy=it.ppy),
                controls=controls, frames_saved=state["written"], duration_s=span,
                actual_fps=(len(arr) - 1) / span if span else 0,
                dropped_total=int(np.sum(gaps - 1)) if len(gaps) else 0,
                dropped_by_buffer_full=overflow,
                max_interval_ms=float(dt.max()) if len(dt) else 0,
                write_error=state["error"])
    with open(base + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    if first is not None:
        print("整幅首帧", "保存成功" if imwrite_safe(base + ".full_first.png", first) else "保存失败")
    print(json.dumps(meta, ensure_ascii=False))
    return 0 if not state["error"] else 1


if __name__ == "__main__":
    sys.exit(main())
