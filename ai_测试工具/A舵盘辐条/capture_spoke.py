# -*- coding: utf-8 -*-
"""A 舵盘辐条：正式工位 D435 采图（只读相机，不改任何配置/代码）。

在树莓派上：
  ~/miniforge3/envs/assembly/bin/python capture_spoke.py full_a0 --n 3
  ~/miniforge3/envs/assembly/bin/python capture_spoke.py full --interactive   # 回车拍一张
每次调用开一次流、丢掉预热帧、连存 n 张原图（PNG 无损）到 <日期>/<标签>_<序号>.png，
并写一份同名 .json 记录分辨率、相机配置 hash。
★ 用正式 config/camera.yaml（640x480）；分辨率、曝光一律不在这里改。
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("label", help="组名+角度，例 full_a0 / miss1_a45 / glove_a0")
    ap.add_argument("--n", type=int, default=3, help="连存几张（默认 3）")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--gap", type=float, default=0.15, help="两张之间隔几秒")
    ap.add_argument("--av-root", default=str(Path.home() / "assembly_vision"))
    ap.add_argument("--interactive", action="store_true",
                    help="交互：每按一次回车拍一张（每张自动编号），输入 q 回车结束")
    ap.add_argument("--date", default=dt.date.today().strftime("%Y%m%d"))
    a = ap.parse_args()

    root = Path(a.av_root)
    sys.path.insert(0, str(root))
    from assemvision.config import load_config
    from assemvision.imgio import imwrite_safe
    from assemvision.sources.factory import make_source

    cam_path = root / "config" / "camera.yaml"
    cam_hash = hashlib.md5(cam_path.read_bytes()).hexdigest()
    cfg = load_config(str(cam_path))
    out = HERE / a.date
    out.mkdir(parents=True, exist_ok=True)

    src = make_source(cfg)
    src.open()
    try:
        for _ in range(a.warmup):
            src.read()
        saved = 0
        total = 10 ** 6 if a.interactive else a.n
        for i in range(total):
            if a.interactive:
                cmd = input("[%s] 第 %d 张：摆好、手移开后按回车（q 回车结束）> " % (a.label, i + 1))
                if cmd.strip().lower() == "q":
                    break
                for _ in range(5):          # 丢掉等待期间的旧帧
                    src.read()
            fr = src.read(want_full=True)
            img = None if fr is None else (fr.left_full if fr.left_full is not None else fr.left)
            if img is None:
                print("第 %d 张取帧失败" % (i + 1))
                continue
            name = "%s_%02d.png" % (a.label, i + 1)
            k = i + 1
            while (out / name).exists():      # 同标签重复运行时不覆盖
                k += 1
                name = "%s_%02d.png" % (a.label, k)
            ok = imwrite_safe(str(out / name), img)
            meta = dict(label=a.label, idx=i + 1, shape=list(img.shape),
                        camera_yaml_md5=cam_hash, ts=time.time())
            (out / (name[:-4] + ".json")).write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
            print("%s %s %s" % ("已保存" if ok else "★保存失败", out / name, img.shape))
            saved += int(bool(ok))
            if not a.interactive:
                time.sleep(a.gap)
    finally:
        src.close()
    return 0 if saved else 1


if __name__ == "__main__":
    raise SystemExit(main())
