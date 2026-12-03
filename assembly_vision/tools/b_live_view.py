# -*- coding: utf-8 -*-
"""B 模块：Pi 桌面实时取景 + 自动测高读数 + 一键采位置（浏览器 noVNC 里看和操作）。

在 Pi 桌面里运行（界面文字为 ASCII）；独占相机，运行前确认 app.py 没在跑，退出时释放相机。
按键：  + / - 放大缩小窗口   s 采当前位置（15帧，原始彩色+深度+元数据全保存）   q/ESC 退出
画面：  绿线=画面中心十字；黄圈=自动定位的顶盖测区；青圈=装配体等效外形；
        绿点=已采过的位置（带编号）；顶部文字=实时读数或「未知：原因」。
★ 只用于取景与采集，不判合格；读数每秒约 3 次，仅供摆放参考。
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assemvision.config import Config, load_config
from assemvision.core.depth import CapTracker
from assemvision.core.segment import Segmenter
from assemvision.imgio import imwrite_safe
from assemvision.sources.d435 import RealSenseSource


def green_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array((46, 40, 0)), np.array((95, 255, 255))) > 0


# OpenCV 自带字体不支持中文：界面文字一律 ASCII，原因按关键词映射
REASONS = (("截断", "part cut by image edge - move toward centre"),
           ("没有围住", "reference ring not surrounding - move toward centre"),
           ("多个", "more than one part in view"),
           ("没有零件", "no part found"),
           ("过小", "part too small"),
           ("有效深度", "no valid depth on cap (glare hole / hand)"),
           ("参考面", "reference plane invalid"),
           ("散布", "cap height spread too large"),
           ("椭圆", "cap ellipse not found"),
           ("移动", "hold still - part moving"),
           ("有效帧不足", "not enough valid frames yet"),
           ("二次定位", "cap re-locate failed"))


def ascii_reason(text):
    for key, en in REASONS:
        if key in text:
            return en
    return "invalid"


def put(img, text, y, color=(255, 255, 255)):
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)


def save_position(src, folder, label, truth, note, frames=15):
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(label=label, truth_mm=truth, note=note, status="incomplete",
                started=time.strftime("%Y-%m-%dT%H:%M:%S"), frames=[])
    t0, got = time.monotonic(), 0
    for i in range(frames):
        f = src.read(want_full=True)
        item = dict(i=i, t=time.monotonic() - t0, ok=False)
        if f is not None and f.depth_points_mm is not None:
            item.update(ok=True, valid_ratio=float(np.isfinite(f.depth_mm).mean()),
                        frame_index=int(f.index))
            meta["profile"] = f.depth_profile
            np.savez_compressed(folder / ("frame_%02d.npz" % i),
                                depth_mm=f.depth_mm, points_mm=f.depth_points_mm)
            imwrite_safe(str(folder / ("frame_%02d.png" % i)), f.left_full)
            got += 1
        meta["frames"].append(item)
    meta["status"] = "ok" if got == frames else "partial_%d_of_%d" % (got, frames)
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2,
                                                  allow_nan=False), encoding="utf-8")
    return meta["status"]


class Worker(threading.Thread):
    """后台计算：主线程只读帧和显示，画面不被分割/定位拖慢。"""

    def __init__(self, seg, tracker):
        super().__init__(daemon=True)
        self.seg, self.tracker = seg, tracker
        self.lock = threading.Lock()
        self.slot = None            # 最新一帧 (bgr, xyz)
        self.result = None
        self.running = True

    def submit(self, bgr, xyz):
        with self.lock:
            self.slot = (bgr, xyz)

    def latest(self):
        with self.lock:
            return self.result

    def run(self):
        last_stable = 0.0
        while self.running:
            with self.lock:
                item, self.slot = self.slot, None
            if item is None:
                time.sleep(0.02)
                continue
            bgr, xyz = item
            try:
                s = self.seg.segment(bgr, scale=1.0)
                part = s.metal_mask.astype(bool) | s.brass_mask.astype(bool)
                self.tracker.add(bgr, xyz, part, green_mask(bgr), s.glove_mask.astype(bool))
                if time.monotonic() - last_stable > 1.0:         # 稳定定位较重，约每秒一次
                    res = self.tracker.stable()
                    last_stable = time.monotonic()
                    with self.lock:
                        self.result = res
            except Exception as exc:                              # noqa: BLE001
                with self.lock:
                    self.result = dict(ok=False, height_mm=None, reason="invalid " + repr(exc)[:40])


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--camera", default=str(ROOT / "config/camera.yaml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--truth-mm", type=float, default=None)
    ap.add_argument("--scale", type=float, default=1.6, help="初始显示放大倍数")
    ap.add_argument("--start-index", type=int, default=9, help="下一个位置编号")
    args = ap.parse_args()
    cam = Config(copy.deepcopy(load_config(args.camera).data))
    cam.set("depth.enabled", True)
    cam.set("depth.backend", "realsense")
    cam.set("realsense.open_retries", 1)
    seg = Segmenter(load_config(str(ROOT / "config/workpiece.yaml")))
    src = RealSenseSource(cam)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    idx = args.start_index
    while any(out.glob("P%02d_*" % idx)):          # 已存在的编号一律跳过，绝不覆盖
        idx += 1
    tracker = CapTracker(frames=10, min_frames=6)
    worker = Worker(seg, tracker)
    worker.start()
    taken, last, res, msg, msg_t = [], 0.0, None, "", 0.0
    first, scale = True, max(0.5, min(3.0, args.scale))
    src.open()
    src.apply_locked_controls()
    try:
        for _ in range(30):
            src.read(want_full=False)
        while True:
            f = src.read(want_full=True)
            if f is None:
                continue
            img = f.left_full.copy()
            now = time.monotonic()
            if f.depth_points_mm is not None and now - last > 0.2:   # 只投递最新帧，不在主线程计算
                last = now
                worker.submit(f.left_full, f.depth_points_mm)
            res = worker.latest()
            h, w = img.shape[:2]
            cv2.line(img, (w // 2, 0), (w // 2, h), (0, 255, 0), 1)
            cv2.line(img, (0, h // 2), (w, h // 2), (0, 255, 0), 1)
            for n, (u, v) in taken:
                cv2.circle(img, (int(u), int(v)), 5, (0, 255, 0), -1)
                put(img, str(n), int(v) - 8) if False else cv2.putText(
                    img, str(n), (int(u) + 7, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 2, cv2.LINE_AA)
            if res and res.get("center_px"):
                c = tuple(int(round(v)) for v in res["center_px"])
                ax = res.get("cap_ellipse", {}).get("axes", (10, 10))
                cv2.circle(img, c, int(round(0.5 * ax[1])), (0, 255, 255), 2)       # 测区
                cv2.ellipse(img, c, (int(ax[0]), int(ax[1])), 0, 0, 360, (255, 255, 0), 1)  # 顶盖椭圆(示意)
            if res is None:
                put(img, "waiting for depth...", 22)
            elif res["ok"]:
                put(img, "CAP HEIGHT %.2f mm  std %.2f  frames %d" % (
                    res["height_mm"], res.get("height_std_mm", 0), res.get("frames_valid", 0)),
                    22, (0, 255, 0))
            else:
                put(img, "UNKNOWN: " + ascii_reason(res["reason"]), 22, (0, 165, 255))
            put(img, "s = capture P%02d   + / - = zoom   q = quit" % idx, h - 12)
            if msg and now - msg_t < 6:
                put(img, msg, 48, (0, 255, 255))
            if first:
                cv2.namedWindow("B live view", cv2.WINDOW_NORMAL)
                cv2.moveWindow("B live view", 0, 0)
                first = False
            shown = img if abs(scale - 1.0) < 1e-6 else cv2.resize(
                img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            cv2.resizeWindow("B live view", shown.shape[1], shown.shape[0])
            cv2.imshow("B live view", shown)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("+"), ord("=")):
                scale = min(3.0, scale + 0.2)
            elif k in (ord("-"), ord("_")):
                scale = max(0.6, scale - 0.2)
            if k in (ord("q"), 27):
                break
            if k == ord("s"):
                label = "P%02d_live" % idx
                pos = tuple(res["center_px"]) if res and res.get("center_px") else None
                try:
                    status = save_position(src, out / label, label, args.truth_mm, "live-view capture")
                except Exception as exc:                       # noqa: BLE001  采集失败不许让取景退出
                    status = "FAILED " + repr(exc)[:60]
                    idx += 1
                else:
                    if pos:
                        taken.append((idx, pos))
                    idx += 1
                msg, msg_t = "saved %s: %s" % (label, status), time.monotonic()
                print(label, status, pos, flush=True)
    finally:
        worker.running = False
        src.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
