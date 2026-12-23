# -*- coding: utf-8 -*-
"""原型验证：2 张实拍 + 由实拍派生的合成用例（旋转、拆手柄、整根拆、遮挡、缩小）。

★ 合成用例是把辐条所在扇区换成相邻缝隙的背景，不等于真实拆件照片；
  阈值就是在这两张实拍上定的，这里的通过率不能当识别准确率。
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

import spoke_check as s

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"


def sector_mask(shape, ring, angle, r0, r1, half):
    cx, cy, radius = ring
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    rr = np.hypot(xx - cx, yy - cy) / radius
    diff = (np.degrees(np.arctan2(yy - cy, xx - cx)) - angle + 180) % 360 - 180
    return (rr >= r0) & (rr <= r1) & (np.abs(diff) <= half)


def erase(image, ring, angle, r0, r1, half):
    """用转过 22.5°（两根辐条正中间）的背景盖住该扇区。"""
    cx, cy, _ = ring
    donor = cv2.warpAffine(image, cv2.getRotationMatrix2D((cx, cy), 22.5, 1.0),
                           (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REFLECT)
    alpha = cv2.GaussianBlur(sector_mask(image.shape, ring, angle, r0, r1, half).astype(np.float32),
                             (9, 9), 2)[..., None]
    return (image * (1 - alpha) + donor * alpha).astype(np.uint8)


def remove_parts(image, ring, positions, handles=(), whole=()):
    out = image.copy()
    for number in tuple(handles) + tuple(whole):
        angle = positions[number - 1]["angle_deg"]
        out = erase(out, ring, angle, 1.035, 1.82, 12.0)
        if number in whole:
            out = erase(out, ring, angle, 0.47, 0.805, 12.0)
    return out


def actual(result):
    return {i["number"]: i["state"] for i in result["positions"] if i["state"] != "complete"}


def rotate(image, ring, degrees):
    """绕舵盘圆心旋转（图像顺时针为正）。"""
    cx, cy, _ = ring
    return cv2.warpAffine(image, cv2.getRotationMatrix2D((cx, cy), -degrees, 1.0),
                          (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REFLECT)


def missing_angles(result):
    return sorted((i["angle_deg"], i["state"]) for i in result["positions"] if i["state"] != "complete")


def same_after_rotation(base, turned, degrees):
    if base["verdict"] != turned["verdict"]:
        return False
    a, b = missing_angles(base), missing_angles(turned)
    if len(a) != len(b):
        return False
    return all(any(state == other and abs((angle + degrees - at + 180) % 360 - 180) <= 6
                   for at, other in b) for angle, state in a)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    full = s.remove_red_annotation(s.read_image(HERE / "input/photo_full_annotated.webp"))
    two = s.remove_red_annotation(s.read_image(HERE / "input/photo_missing_two.jpg"))
    full_base, two_base = s.check_wheel(full), s.check_wheel(two)
    ring, positions = full_base["ring"], full_base["positions"]
    rows = []

    def record(group, name, passed, verdict, detail):
        rows.append(dict(group=group, case=name, passed=bool(passed), verdict=verdict, detail=detail))

    def expect(group, name, image, verdict, expected, save=False):
        result = s.check_wheel(image)
        got = actual(result)
        record(group, name, result["verdict"] == verdict and got == expected, result["verdict"],
               "期望 %s 实得 %s" % (expected, got))
        if save:
            s.write_image(OUT / (name + ".jpg"), s.draw_result(image, result))

    expect("实拍", "photo_full", full, "complete", {}, True)
    expect("实拍", "photo_missing_two", two, "incomplete",
           {2: "spoke_missing", 8: "spoke_missing"}, True)

    for degrees in (7, 22, 38, 45, 91, 133, 200, 301):
        for label, image, base in (("full", full, full_base), ("two", two, two_base)):
            turned = s.check_wheel(rotate(image, base["ring"], degrees))
            record("旋转", "rot_%s_%d" % (label, degrees), same_after_rotation(base, turned, degrees),
                   turned["verdict"], str(actual(turned)))

    for n in range(1, 9):
        expect("拆1个手柄", "handle_%d" % n, remove_parts(full, ring, positions, handles=(n,)),
               "incomplete", {n: "handle_missing"}, n == 3)
        expect("整根拆1根", "whole_%d" % n, remove_parts(full, ring, positions, whole=(n,)),
               "incomplete", {n: "spoke_missing"}, n == 6)
    for a, b in ((1, 2), (3, 7), (5, 6)):
        expect("拆2个手柄", "handles_%d_%d" % (a, b), remove_parts(full, ring, positions, handles=(a, b)),
               "incomplete", {a: "handle_missing", b: "handle_missing"})
        expect("整根拆2根", "wholes_%d_%d" % (a, b), remove_parts(full, ring, positions, whole=(a, b)),
               "incomplete", {a: "spoke_missing", b: "spoke_missing"})
        expect("混合拆", "mixed_%d_%d" % (a, b),
               remove_parts(full, ring, positions, handles=(a,), whole=(b,)),
               "incomplete", {a: "handle_missing", b: "spoke_missing"}, a == 1)

    # 遮挡：蓝手套必须报看不清；其他遮挡物至少不能报完整
    for color_name, color in (("blue_glove", (200, 90, 20)), ("plain_skin", (120, 150, 200))):
        for n in (1, 4, 7):
            image = full.copy()
            image[sector_mask(image.shape, ring, positions[n - 1]["angle_deg"], 0.9, 1.9, 18)] = color
            result = s.check_wheel(image, ring=ring)
            state = result["positions"][n - 1]["state"]
            passed = (result["verdict"] == "unknown" if color_name == "blue_glove"
                      else result["verdict"] != "complete")
            record("遮挡", "%s_%d" % (color_name, n), passed, result["verdict"], "该位 %s" % state)
            if n == 1:
                s.write_image(OUT / ("%s.jpg" % color_name), s.draw_result(image, result))

    # 缩小：估计 D435 640×480 下外圈半径约 30～50 px
    for scale in (0.5, 0.35, 0.25, 0.2, 0.15):
        for label, image, verdict, expected in (
                ("full", full, "complete", {}),
                ("two", two, "incomplete", {2: "spoke_missing", 8: "spoke_missing"}),
                ("handle", remove_parts(full, ring, positions, handles=(3,)), "incomplete",
                 {3: "handle_missing"})):
            small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            result = s.check_wheel(small)
            r = result["ring"][2] if result["ring"] else 0
            record("缩小", "scale_%s_%.2f" % (label, scale),
                   result["verdict"] == verdict and actual(result) == expected, result["verdict"],
                   "外圈半径 %.0fpx，期望 %s 实得 %s" % (r, expected, actual(result)))

    with open(OUT / "results.csv", "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for row in rows:
        total = groups.setdefault(row["group"], [0, 0])
        total[0] += row["passed"]
        total[1] += 1
    for name, (ok, n) in groups.items():
        print("%-10s %d/%d" % (name, ok, n))
    for row in rows:
        if not row["passed"]:
            print("FAIL", row["case"], row["verdict"], row["detail"])
    # ★ 安全底线：任何缺件/遮挡用例都不得报"完整"
    unsafe = [r["case"] for r in rows
              if r["verdict"] == "complete" and "full" not in r["case"]]
    print("缺件或遮挡却报完整：", unsafe or "无")
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
