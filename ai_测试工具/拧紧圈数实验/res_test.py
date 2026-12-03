# -*- coding: utf-8 -*-
"""D435 彩色分辨率对比测试（树莓派桌面上运行，只读复用 camera.yaml 的控件，不写任何配置）。

键：1=640x480  2=848x480  3=1280x720  4=1920x1080（均 30fps）
    s=存当前原图   q/ESC=退出
窗口统一缩放到 1280 宽显示：640 的会被放大 2 倍（看得出软），1280 的 1:1，1920 的缩小。
HUD：模式 / 实测 fps / 画面中心清晰度(拉普拉斯方差) / fx / USB。
★ 换分辨率后内参随之变，主程序的标定(c1/c3)只对 640x480 有效，本程序仅用于看清晰度与帧率。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

_FONTS = ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
          "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
          "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
          r"C:\Windows\Fonts\msyh.ttc"]


def _draw_msg(img, text, ok):
    """在画面底部居中画一条大号提示（PIL + 中文字体；缺字体时退回 putText 的英文）。"""
    import cv2                                               # 模块级未导入 cv2（main 里才导入）
    h, w = img.shape[:2]
    bg = (0, 120, 0) if ok else (0, 0, 200)
    cv2.rectangle(img, (0, h - 70), (w, h), bg, -1)
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = None
        for p in _FONTS:
            if os.path.exists(p):
                font = ImageFont.truetype(p, 34)
                break
        if font is None:
            raise RuntimeError("no font")
        strip = Image.fromarray(img[h - 70:h, :, ::-1].copy())
        ImageDraw.Draw(strip).text((20, 14), text, font=font, fill=(255, 255, 255))
        img[h - 70:h] = np.asarray(strip)[..., ::-1]
    except Exception:                                        # noqa: BLE001
        cv2.putText(img, "SAVED" if ok else "SAVE FAILED", (20, h - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)


MODES = {ord("1"): (640, 480), ord("2"): (848, 480), ord("3"): (1280, 720), ord("4"): (1920, 1080)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.path.expanduser("~/assembly_vision"))
    ap.add_argument("--out", default=os.path.expanduser("~/assembly_vision/data/probe/turncount_20261201"))
    ap.add_argument("--start", type=int, default=1)
    a = ap.parse_args()
    sys.path.insert(0, a.project)
    import cv2
    import pyrealsense2 as rs
    import yaml
    from assemvision.imgio import imwrite_safe

    with open(os.path.join(a.project, "config", "camera.yaml"), encoding="utf-8") as f:
        ctrls = yaml.safe_load(f)["realsense"].get("controls", {})

    def start(w: int, h: int):
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, 30)
        prof = pipe.start(cfg)
        dev = prof.get_device()
        sensor = [s for s in dev.query_sensors() if "rgb" in s.get_info(rs.camera_info.name).lower()][0]
        for k, v in sorted(ctrls.items(), key=lambda kv: not kv[0].startswith("enable_")):
            opt = getattr(rs.option, k, None)
            if opt is not None and sensor.supports(opt):
                sensor.set_option(opt, float(v))
        it = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        return pipe, it.fx, dev.get_info(rs.camera_info.usb_type_descriptor)

    win = "RES TEST  1:640x480 2:848x480 3:1280x720 4:1920x1080  s:save q:quit"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    key0 = ord(str(a.start))
    w, h = MODES[key0]
    pipe, fx, usb = start(w, h)
    stamps, last = [], None
    results = {}
    save_msg = {"text": "", "ok": True, "t": 0.0}
    try:
        while True:
            try:
                fr = pipe.wait_for_frames(2000).get_color_frame()
                fails = 0
            except Exception as e:                           # noqa: BLE001
                # 取帧失败不退出：记录后重开流（此前这里直接 break 造成「闪退」）
                fails = locals().get("fails", 0) + 1
                print("取帧失败 %d 次" % fails, w, h, str(e)[:60], flush=True)
                if fails >= 2:
                    try:
                        pipe.stop()
                    except Exception:                        # noqa: BLE001
                        pass
                    time.sleep(1.0)
                    pipe, fx, usb = start(w, h)
                    stamps, fails = [], 0
                cv2.waitKey(1)
                continue
            now = time.monotonic()
            img = np.asanyarray(fr.get_data()).copy()
            last = img
            stamps.append(now)
            stamps = [t for t in stamps if now - t < 2.0]
            fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 2 else 0.0
            ch, cw = img.shape[0] // 3, img.shape[1] // 3
            g = cv2.cvtColor(img[ch:2 * ch, cw:2 * cw], cv2.COLOR_BGR2GRAY)
            sharp = cv2.Laplacian(g, cv2.CV_64F).var()
            results[(w, h)] = (fps, sharp, fx)
            s = 1280.0 / w
            show = cv2.resize(img, (1280, int(h * s)), interpolation=cv2.INTER_LINEAR)
            cv2.rectangle(show, (0, 0), (1280, 28), (0, 0, 0), -1)
            cv2.putText(show, "%dx%d  %.1f fps  sharp(center) %.1f  fx %.1f  USB %s" % (
                w, h, fps, sharp, fx, usb), (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            # 保存提示：按 s 后在画面中央下方显示 3 秒（成功绿色 / 失败红色）
            if save_msg["text"] and now - save_msg["t"] < 3.0:
                _draw_msg(show, save_msg["text"], save_msg["ok"])
            cv2.imshow(win, show)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("s") and last is not None:
                p = os.path.join(a.out, "res_%dx%d_%s.png" % (w, h, time.strftime("%H%M%S")))
                ok = imwrite_safe(p, last)
                print("保存", p, "成功" if ok else "失败", flush=True)
                save_msg.update(text=("已保存  " + os.path.basename(p)) if ok else "保存失败！",
                                ok=ok, t=time.monotonic())
            if k in MODES and MODES[k] != (w, h):
                pipe.stop()
                w, h = MODES[k]
                try:
                    pipe, fx, usb = start(w, h)
                except Exception as e:                       # noqa: BLE001
                    print("该模式开流失败", w, h, e, flush=True)
                    w, h = 640, 480
                    pipe, fx, usb = start(w, h)
                stamps = []
    finally:
        try:
            pipe.stop()
        except Exception:                                    # noqa: BLE001
            pass
        cv2.destroyAllWindows()
        for (rw, rh), (f, sh, x) in results.items():
            print("RESULT %dx%d fps=%.1f sharp=%.1f fx=%.1f" % (rw, rh, f, sh, x), flush=True)
        print("camera released", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
