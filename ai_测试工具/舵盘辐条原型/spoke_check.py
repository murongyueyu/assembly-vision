# -*- coding: utf-8 -*-
"""舵盘辐条完整性离线原型：8 个方位 × （圈内段 + 外侧手柄）分别判定。

★ 只是离线原型：阈值是在两张手机照片（木桌背景）上定的，
  没有用 D435 / 料盘黑底验证，不接主程序、不改 assembly_vision 下任何文件。

做法（不做前景分割）：
  1. 霍夫圆找外圈，半径 R；之后所有环带都按 R 的比例取，不依赖 mm/px。
  2. 以圆心做极坐标展开，辐条变成竖条。
  3. 每个半径行上，"角向梯度明显高于环带背景" 记为命中；
     一段的得分 = 命中行占比，即径向连续性（外圈侧壁那种切向弧不会连续命中）。
  4. 内外 16 段共用一个相位（45° 梳齿）对齐角度，缺几段仍能定位。

用法：
  python spoke_check.py 照片1 [照片2 ...] --out 输出目录
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ★ 以下全部是原型参数，换相机/背景必须重新实测确认
PARAMS = dict(
    inner_band=(0.53, 0.76),     # 圈内段环带（×外圈半径），避开轮毂和圈内侧壁
    outer_band=(1.12, 1.48),     # 外侧手柄环带，避开外圈和手柄尖端
    angle_bins=720,              # 极坐标角向采样数（0.5°）
    radial_rows=64,              # 每条环带的半径采样行数
    window_deg=5.0,              # 每段统计的角向半宽
    refine_deg=5.0,              # 单段允许偏离梳齿的角度
    edge_k=3.0,                  # 命中门限 = 环带梯度中位数 × edge_k
    edge_floor=14.0,              # 命中门限下限（避免纯平背景放大噪声）
    present_min=0.60,            # 连续性 ≥ 此值判"有"
    absent_max=0.25,             # 连续性 ≤ 此值判"无"，两者之间判"看不清"
    glove_max=0.04,              # 扇区内蓝手套像素占比超过它判"看不清"
    min_radius_px=28,            # 外圈半径小于它不判（分辨率不够）
)

STATE_TEXT = {
    "complete": "完整",
    "handle_missing": "缺外侧手柄",
    "spoke_missing": "整根缺失",
    "abnormal": "异常",
    "unknown": "看不清",
}


def read_image(path) -> np.ndarray:
    # ★ 中文路径：不能用裸 cv2.imread
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("读不到图片：%s" % path)
    return image


def write_image(path, image) -> None:
    ok, data = cv2.imencode(Path(path).suffix, image)
    if not ok:
        raise ValueError("图片编码失败：%s" % path)
    data.tofile(str(path))


def remove_red_annotation(image: np.ndarray) -> np.ndarray:
    """照片上手画的红框会形成假边缘，按纯红色抠掉后修补。"""
    b, g, r = [c.astype(np.int16) for c in cv2.split(image)]
    red = ((r > 190) & (r - g > 90) & (r - b > 90)).astype(np.uint8) * 255
    if not red.any():
        return image
    red = cv2.dilate(red, np.ones((7, 7), np.uint8))
    return cv2.inpaint(image, red, 5, cv2.INPAINT_TELEA)


def find_ring(image: np.ndarray):
    """返回外圈 (cx, cy, R)；找不到返回 None。"""
    gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 5)
    short = min(gray.shape)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT_ALT, 1.5, max(5, short // 60),
                               param1=100, param2=0.75,
                               minRadius=max(12, short // 20), maxRadius=short // 2)
    if circles is None:
        return None
    circles = circles[0]
    # 同心圆最多的那一组是舵盘（外圈两条边 + 轮毂 + 轴承）
    def mates(c):
        return circles[np.hypot(circles[:, 0] - c[0], circles[:, 1] - c[1]) < 0.12 * c[2]]
    group = max((mates(c) for c in circles), key=lambda g: (len(g), g[:, 2].max()))
    outer = group[np.argmax(group[:, 2])]
    return tuple(float(v) for v in outer)


def _polar_gradient(gray, cx, cy, radius, band, p):
    """返回 (角向梯度幅值[rows, bins], 是否全部落在画面内[bins])。"""
    angles = np.linspace(0, 2 * np.pi, p["angle_bins"], endpoint=False)
    radii = np.linspace(band[0], band[1], p["radial_rows"]) * radius
    mx = (cx + np.outer(radii, np.cos(angles))).astype(np.float32)
    my = (cy + np.outer(radii, np.sin(angles))).astype(np.float32)
    inside = ((mx >= 0) & (my >= 0) & (mx < gray.shape[1] - 1) & (my < gray.shape[0] - 1)).all(axis=0)
    polar = cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    wrap = np.hstack([polar[:, -8:], polar, polar[:, :8]]).astype(np.float32)
    wrap = cv2.GaussianBlur(wrap, (3, 1), 0.8)
    grad = np.abs(cv2.Sobel(wrap, cv2.CV_32F, 1, 0, ksize=3)) / 4.0
    return grad[:, 8:-8], inside


def _continuity(grad, p):
    """每个角度的径向连续性：窗口内出现明显边缘的半径行占比。

    ★ 门限取整条环带梯度中位数的倍数；要求每行窗口内至少约 20% 像素超限，
      单条木纹、反光细线占不到这么多。
    """
    threshold = max(float(np.median(grad)) * p["edge_k"], p["edge_floor"])
    half = max(1, int(round(p["window_deg"] * p["angle_bins"] / 360)))
    wrap = np.hstack([grad[:, -half:], grad, grad[:, :half]])
    windows = np.lib.stride_tricks.sliding_window_view(wrap, 2 * half + 1, axis=1)
    return (np.percentile(windows, 80, axis=2) > threshold).mean(axis=0)


def check_wheel(image: np.ndarray, ring=None, params=None) -> dict:
    """纯函数：输入 BGR 图，返回 8 个方位的两段状态。任何前提不满足都是 unknown。"""
    p = dict(PARAMS, **(params or {}))
    ring = ring or find_ring(image)
    result = dict(ok=False, verdict="unknown", reason="", ring=ring, positions=[])
    if ring is None:
        result["reason"] = "没有找到舵盘外圈"
        return result
    cx, cy, radius = ring
    if radius < p["min_radius_px"]:
        result["reason"] = "外圈半径只有 %.0f px，分辨率不足" % radius
        return result
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    glove = cv2.inRange(hsv, (91, 90, 40), (130, 255, 255))
    bins = p["angle_bins"]
    step = 360.0 / bins
    scores, insides, strength = {}, {}, 0.0
    for name in ("inner", "outer"):
        grad, insides[name] = _polar_gradient(gray, cx, cy, radius, p[name + "_band"], p)
        scores[name] = _continuity(grad, p)
        strength = strength + grad.mean(axis=0) / max(float(np.median(grad)), 1.0)
    # 共用相位：8 个齿上内外得分之和最大
    period = bins // 8
    comb = strength.reshape(8, period).sum(axis=0)
    comb = np.convolve(np.hstack([comb[-6:], comb, comb[:6]]), np.ones(13) / 13, "valid")
    phase = int(np.argmax(comb))
    # 从正上方（图像角 270°）起顺时针编号 1..8
    teeth = [(phase + k * period) % bins for k in range(8)]
    teeth.sort(key=lambda t: ((t * step - 270.0 + 22.5) % 360.0))
    refine = int(round(p["refine_deg"] / step))
    half = int(round(p["window_deg"] / step))
    for number, tooth in enumerate(teeth, start=1):
        item = dict(number=number, angle_deg=tooth * step)
        for name in ("inner", "outer"):
            near = np.arange(tooth - refine, tooth + refine + 1) % bins
            best = int(near[np.argmax(scores[name][near])])
            score = float(scores[name][best])
            sector = np.arange(best - half, best + half + 1) % bins
            radii = np.linspace(*p[name + "_band"], 24) * radius
            theta = np.radians(sector * step)
            xs = np.clip((cx + np.outer(radii, np.cos(theta))).astype(int), 0, image.shape[1] - 1)
            ys = np.clip((cy + np.outer(radii, np.sin(theta))).astype(int), 0, image.shape[0] - 1)
            if not insides[name][sector].all():
                state = "unknown"          # 出画
            elif float((glove[ys, xs] > 0).mean()) > p["glove_max"]:
                state = "unknown"          # 手套遮挡
            elif score >= p["present_min"]:
                state = "present"
            elif score <= p["absent_max"]:
                state = "absent"
            else:
                state = "unknown"
            item[name] = state
            item[name + "_score"] = round(score, 3)
        pair = (item["inner"], item["outer"])
        if "unknown" in pair:
            item["state"] = "unknown"
        else:
            item["state"] = {("present", "present"): "complete",
                             ("present", "absent"): "handle_missing",
                             ("absent", "absent"): "spoke_missing",
                             ("absent", "present"): "abnormal"}[pair]
        result["positions"].append(item)
    states = [i["state"] for i in result["positions"]]
    # ★ 有明确缺件就报不完整；只要还有看不清，绝不报完整
    if any(s in ("handle_missing", "spoke_missing", "abnormal") for s in states):
        result["verdict"] = "incomplete"
    elif "unknown" in states:
        result["verdict"] = "unknown"
        result["reason"] = "有方位看不清"
    else:
        result["verdict"] = "complete"
    result["ok"] = True
    return result


def draw_result(image: np.ndarray, result: dict) -> np.ndarray:
    canvas = image.copy()
    if result["ring"] is None:
        return canvas
    cx, cy, radius = result["ring"]
    colors = {"present": (70, 200, 60), "absent": (50, 50, 235), "unknown": (0, 190, 255)}
    width = max(2, int(radius / 28))
    labels = []
    for item in result["positions"]:
        theta = np.radians(item["angle_deg"])
        direction = np.array([np.cos(theta), np.sin(theta)])
        for name in ("inner", "outer"):
            a, b = [tuple(np.int32(np.array([cx, cy]) + direction * radius * r))
                    for r in PARAMS[name + "_band"]]
            cv2.line(canvas, a, b, colors[item[name]], width, cv2.LINE_AA)
        at = np.array([cx, cy]) + direction * radius * 1.85
        text = str(item["number"])
        if item["state"] != "complete":
            text += " " + STATE_TEXT[item["state"]]
        labels.append((text, tuple(at), (30, 150, 20) if item["state"] == "complete" else (200, 20, 20)))
    title = {"complete": "完整：8/8", "incomplete": "零件不完整", "unknown": "无法判断"}[result["verdict"]]
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    size = max(16, int(radius / 6))
    try:
        font = ImageFont.truetype("msyh.ttc", size)
    except OSError:
        font = ImageFont.load_default()
    for text, at, color in labels:
        draw.text(at, text, font=font, fill=color, anchor="mm", stroke_width=3, stroke_fill=(255, 255, 255))
    draw.text((cx, cy - radius * 2.35), title, font=font, anchor="mm", stroke_width=4,
              stroke_fill=(255, 255, 255), fill=(30, 150, 20) if result["verdict"] == "complete" else (200, 20, 20))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="舵盘辐条完整性离线原型")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default="", help="标注图输出目录")
    args = ap.parse_args(argv)
    for path in args.images:
        image = remove_red_annotation(read_image(path))
        result = check_wheel(image)
        print("%s -> %s %s" % (Path(path).name, result["verdict"], result["reason"]))
        for i in result["positions"]:
            print("   #%d %5.1f°  内 %-7s %.2f   外 %-7s %.2f   %s" % (
                i["number"], i["angle_deg"], i["inner"], i["inner_score"],
                i["outer"], i["outer_score"], STATE_TEXT[i["state"]]))
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            write_image(Path(args.out) / (Path(path).stem + "_result.jpg"), draw_result(image, result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
