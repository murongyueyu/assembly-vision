# -*- coding: utf-8 -*-
"""B 模块：顶盖位置网格采集（一次运行 = 一个位置）。

只采不判：同帧彩色PNG + 对齐深度/XYZ(NPZ) + 元数据，全部保留，失败/空洞帧也不删。
用法（在 Pi 上，普通桌面权限、USB3、确认 app.py 没在跑）：
    python tools/b_position_grid.py --out data/probe/B_grid_20261203 --label P01 --truth-mm 68.0
同一 --out 下每个 --label 一个子目录，已存在则拒绝覆盖。
离线分析另见 tools/b_position_grid_analyze.py。
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assemvision.config import Config, load_config
from assemvision.imgio import imwrite_safe
from assemvision.sources.d435 import RealSenseSource


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--camera", default=str(ROOT / "config/camera.yaml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True, help="位置标签，如 P01")
    ap.add_argument("--frames", type=int, default=15)
    ap.add_argument("--truth-mm", type=float, default=None, help="游标卡尺真值（顶盖到绿垫）")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    if args.frames < 1:
        ap.error("--frames 必须为正整数")
    folder = Path(args.out).resolve() / args.label
    folder.mkdir(parents=True, exist_ok=False)
    cam = Config(copy.deepcopy(load_config(args.camera).data))
    cam.set("depth.enabled", True)
    cam.set("depth.backend", "realsense")
    cam.set("realsense.open_retries", 1)
    src = RealSenseSource(cam)
    meta = dict(label=args.label, truth_mm=args.truth_mm, note=args.note, status="incomplete",
                started=time.strftime("%Y-%m-%dT%H:%M:%S"), frames=[])
    rc = 1
    try:
        src.open()
        src.apply_locked_controls()
        for _ in range(int(cam.get("capture.warmup_frames", 30))):
            src.read(want_full=False)
        t0 = time.monotonic()
        got = 0
        for i in range(args.frames):
            f = src.read(want_full=True)
            item = dict(i=i, t=time.monotonic() - t0, ok=False)
            if f is not None and f.depth_points_mm is not None:
                valid = np.isfinite(f.depth_mm)
                item.update(ok=True, valid_ratio=float(valid.mean()), frame_index=int(f.index))
                meta["profile"] = f.depth_profile
                np.savez_compressed(folder / ("frame_%02d.npz" % i),
                                    depth_mm=f.depth_mm, points_mm=f.depth_points_mm)
                if not imwrite_safe(str(folder / ("frame_%02d.png" % i)), f.left_full):
                    item["color_saved"] = False
                got += 1
            meta["frames"].append(item)
        elapsed = time.monotonic() - t0
        meta.update(fps_measured=got / elapsed if elapsed > 0 else None, elapsed_s=elapsed,
                    status="ok" if got == args.frames else "partial_%d_of_%d" % (got, args.frames))
        rc = 0 if got else 1
    except Exception as exc:                                   # noqa: BLE001
        meta["error"] = repr(exc)
    finally:
        src.close()
        (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2,
                                                      allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "frames"}, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
