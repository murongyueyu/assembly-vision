"""单窗口自动检测会话（2026-11-05）。

把原来"弹第二个窗口 + 稳定 2 秒"的流程改成：主界面内画一个固定检测框，
到达该工序后延迟 `arm_delay_seconds` 自动开始，框内轮廓短暂稳定就测量。
本模块只负责计时/门控状态，测量仍交给 integration 的既有接口。
"""
from __future__ import annotations

import cv2
import numpy as np

from .auto_length_gate import PlacementGate


def green_fraction(image, zone, settings):
    """框内“绿垫”像素占比；顶盖盖住框时该值接近 0。"""
    x, y, w, h = [int(v) for v in zone]
    height, width = image.shape[:2]
    x, y = max(0, x), max(0, y)
    w, h = min(w, width - x), min(h, height - y)
    if w <= 0 or h <= 0:
        return 0.0
    crop = image[y:y + h, x:x + w]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lower = np.array(settings['green_hsv_lower'], np.uint8)
    upper = np.array(settings['green_hsv_upper'], np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    return float(np.count_nonzero(mask)) / float(w * h)



class AutoLengthSession:
    def __init__(self, settings, stage, calibration):
        self.settings = settings
        self.stage = stage
        self.calibration = calibration
        self.zone = tuple(int(v) for v in settings['zone'])
        self.hold = float(settings['hold_seconds'])
        self.arm_delay = float(settings.get('arm_delay_seconds', 2.0))
        self.gate = PlacementGate(settings)
        self.armed_at = None
        self.last_index = -1

    def reset(self):
        self.gate.reset()
        self.armed_at = None
        self.last_index = -1
