# -*- coding: utf-8 -*-
"""B 深度自动化纯函数测试（2026-12-03）：自动定位 / 环形参考 / 空洞 / 离群 / 位置修正。
★ 这只证明函数与判据；不是主程序自动测高的验收，也不是真机精度。"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from assemvision.core.depth import (apply_position_correction, fit_plane_robust,  # noqa: E402
                                    fit_position_correction, measure_cap_auto,
                                    reject_outliers_mad, ring_reference_mask)

W, H, F = 640, 480, 600.0


def scene(center=(320, 240), cap_h=68.0, tilt=(0.0, 0.0), radius=45, base=440.0, bias=None, seed=0):
    """绿垫斜平面 + 圆形装配体（轮盘）+ 中央顶盖抬高 cap_h；返回 xyz, part, green。"""
    rng = np.random.default_rng(seed)
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float64)
    # 真正的三维平面 n·p=off。零件/顶盖是「沿法向抬高 h」的平行平面，再与像素射线求交
    # （沿 Z 直接减 h 在倾斜桌面上会让真值偏离法向高度，是合成数据自身的假象）
    sn = np.sqrt(1.0 + tilt[0] ** 2 + tilt[1] ** 2)

    def ray_z(h):
        return (base - h * sn) / (1.0 - tilt[0] * (uu - W / 2) / F - tilt[1] * (vv - H / 2) / F)
    d2 = (uu - center[0]) ** 2 + (vv - center[1]) ** 2
    part = d2 <= radius ** 2
    hub = d2 <= (0.2 * radius) ** 2
    z = np.where(hub, ray_z(cap_h), np.where(part, ray_z(55.0), ray_z(0.0)))
    if bias is not None:
        z = z + bias(uu, vv)
    z = z + rng.normal(0, 0.3, z.shape)
    xyz = np.dstack(((uu - W / 2) / F * z, (vv - H / 2) / F * z, z))
    return xyz, part, ~part


def check_height_position_independent():
    got = []
    for c in [(320, 240), (120, 90), (520, 90), (120, 400), (520, 400)]:
        xyz, part, green = scene(c, cap_h=68.0, tilt=(0.06, -0.04))
        r = measure_cap_auto(xyz, part, green)
        assert r["ok"], (c, r["reason"])
        got.append(r["height_mm"])
    assert max(got) - min(got) < 1.0, got           # 倾斜桌面下各位置一致（合成）
    assert abs(np.mean(got) - 68.0) < 1.0, got


def check_base_disc_does_not_bias_hub():
    """斜视时贴桌的底座圆盘露在轮盘旁边：不能把测区拽到轮辐上（P04 实测）。"""
    xyz, part, green = scene(center=(190, 380), cap_h=68.0)
    vv, uu = np.mgrid[0:H, 0:W]
    base = (uu - 225) ** 2 + (vv - 345) ** 2 <= 28 ** 2
    base &= ~part
    xyz[..., 2][base] -= 6.0                           # 底座圆盘只比桌面高几毫米
    xyz[..., 0][base] = ((uu - W / 2) / F * xyz[..., 2])[base]
    xyz[..., 1][base] = ((vv - H / 2) / F * xyz[..., 2])[base]
    r = measure_cap_auto(xyz, part | base, green & ~base)
    assert r["ok"], r["reason"]
    assert abs(r["height_mm"] - 68.0) < 1.5, r["height_mm"]
    assert np.hypot(r["center_px"][0] - 190, r["center_px"][1] - 380) < 4, r["center_px"]


def check_cap_ellipse_center():
    """顶盖是斜视的椭圆：中心取椭圆中心，不取轮圈/外形质心；找不到 → 未知。"""
    from assemvision.core.depth import locate_cap_ellipse
    img = np.full((H, W, 3), (60, 150, 40), np.uint8)
    img = cv2.circle(img, (320, 240), 45, (90, 140, 170), 6)             # 轮圈（外形质心在这）
    for a in range(0, 360, 45):                                           # 轮辐
        x, y = 320 + 40 * np.cos(np.deg2rad(a)), 240 + 40 * np.sin(np.deg2rad(a))
        x0, y0 = 320 + 26 * np.cos(np.deg2rad(a)), 240 + 26 * np.sin(np.deg2rad(a))
        img = cv2.line(img, (int(x0), int(y0)), (int(x), int(y)), (90, 130, 160), 3)
    img = cv2.ellipse(img, (338, 252), (15, 12), 30, 0, 360, (100, 150, 180), -1)
    img = cv2.ellipse(img, (338, 252), (15, 12), 30, 0, 360, (30, 60, 90), 2)  # 斜视的顶盖椭圆
    got = locate_cap_ellipse(img, (328, 246), 35)   # 种子=轮圈中心；真实顶盖相对它偏约8~12px
    assert got is not None, "应找到顶盖椭圆"
    assert np.hypot(got["center"][0] - 338, got["center"][1] - 252) < 6.0   # 离种子约11px；实测定位误差3~6px, got["center"]
    assert locate_cap_ellipse(np.full((H, W, 3), (60, 150, 40), np.uint8), (320, 240), 35) is None


def _color_scene(center, seed):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (60, 150, 40), np.uint8)
    img = cv2.circle(img, center, 45, (90, 140, 170), 6)
    for a in range(0, 360, 45):
        x, y = center[0] + 40 * np.cos(np.deg2rad(a)), center[1] + 40 * np.sin(np.deg2rad(a))
        x0, y0 = center[0] + 26 * np.cos(np.deg2rad(a)), center[1] + 26 * np.sin(np.deg2rad(a))
        img = cv2.line(img, (int(x0), int(y0)), (int(x), int(y)), (90, 130, 160), 3)
    img = cv2.ellipse(img, center, (18, 15), 20, 0, 360, (100, 150, 180), -1)
    img = cv2.ellipse(img, center, (18, 15), 20, 0, 360, (30, 60, 90), 2)
    return np.clip(img.astype(np.int16) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)


def check_cap_tracker_stable_and_moving():
    """静止：多帧稳定定位得到固定圆心与中位数高度；移动：输出未知，不给乱跳的读数。"""
    from assemvision.core.depth import CapTracker
    t = CapTracker(frames=10, min_frames=6)
    for i in range(10):
        xyz, part, green = scene((320, 240), cap_h=68.0, seed=i)
        t.add(_color_scene((320, 240), i), xyz, part, green)
    r = t.stable()
    assert r["ok"], r["reason"]
    assert abs(r["height_mm"] - 68.0) < 1.5 and r["height_std_mm"] < 1.0, r
    assert np.hypot(r["center_px"][0] - 320, r["center_px"][1] - 240) < 4, r["center_px"]
    t.reset()
    for i in range(10):
        c = (250 + 12 * i, 240)
        xyz, part, green = scene(c, cap_h=68.0, seed=i)
        t.add(_color_scene(c, i), xyz, part, green)
    r = t.stable()
    assert not r["ok"] and r["height_mm"] is None and "移动" in r["reason"], r
    assert CapTracker().stable()["ok"] is False                   # 没有帧 → 未知


def check_part_settle_gate():
    """放置检测：不依赖固定小框；手在、移动、消失都清零，静止满 hold 才放行。"""
    from assemvision.core.depth import PartSettleGate
    g = PartSettleGate(hold_s=2.0)
    _, part, _ = scene((200, 200))
    assert g.update(np.zeros_like(part), 0, 0.0)["state"] == "absent"
    t = 1.0
    assert g.update(part, 0, t)["state"] == "moving"                    # 首次见到只建立参考
    for _ in range(3):
        t += 0.4
        r = g.update(part, 0, t)
    assert r["state"] == "holding" and 1.0 < r["hold_s"] < 2.0, r
    assert g.update(part, 500, t + 0.4)["state"] == "hand"              # 手在画面 → 清零
    assert g.update(part, 0, t + 0.8)["state"] == "moving"
    _, shifted, _ = scene((215, 200))
    t += 1.2
    g.update(part, 0, t)
    g.update(shifted, 0, t + 0.4)                                       # 单帧超限：忽略（质心会抖）
    assert g.update(shifted, 0, t + 0.8)["state"] == "moving"           # 连续两帧超限 → 清零
    g2 = PartSettleGate(hold_s=1.0)
    t = 0.0
    for _ in range(6):
        t += 0.4
        r = g2.update(part, 0, t)
    assert r["state"] == "ready", r                                     # 在画面任意位置都可放行


def check_part_settle_gate_image_diff():
    """用图像差判静止：质心抖动不影响；真实平移/手在画面/零件消失才清零。"""
    from assemvision.core.depth import PartSettleGate
    _, part, _ = scene((300, 220))
    base = _color_scene((300, 220), 0)
    gray = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    g = PartSettleGate(hold_s=1.0)
    t, r = 0.0, None
    for i in range(8):                                   # 静止：只有传感器噪声 + 质心掩膜抖动
        t += 0.3
        jitter = np.roll(part, (i % 3) - 1, axis=1)       # 掩膜每帧抖 ±1px，质心也抖
        r = g.update(jitter, 0, t, gray(_color_scene((300, 220), i)))
    assert r["state"] == "ready", r
    M = np.float32([[1, 0, 6], [0, 1, 0]])               # 整幅平移6px：真移动
    moved = cv2.warpAffine(base, M, (W, H))
    r = g.update(part, 0, t + 0.3, gray(moved))
    assert r["state"] == "moving", r
    assert g.update(part, 800, t + 0.6, gray(moved))["state"] == "hand"


def check_accuracy_tiers():
    """阶梯验收：满足任意一档即通过；极端值不否决；未知不计入误差但单独报告。"""
    from assemvision.core.depth import evaluate_accuracy_tiers
    # 一半以上在0.1mm内，另一半偏得很远（66~69.7）也直接通过
    errs = [0.02, -0.05, 0.08, 0.1, 0.0, 1.6, -2.06, 1.64, 0.9, -1.2]
    r = evaluate_accuracy_tiers(errs)
    assert r["passed"] and r["strictest_passed"] == 0.1 and r["tiers"][0]["fraction"] == 0.5, r
    # 70%在0.5内算通过；69%不通过
    ok = evaluate_accuracy_tiers([0.4] * 7 + [0.9, 0.95, 0.99])
    assert ok["passed"] and ok["strictest_passed"] == 0.5, ok
    bad = evaluate_accuracy_tiers([0.4] * 6 + [0.9, 0.95, 0.99, 1.2])
    assert not bad["passed"] and bad["strictest_passed"] is None, bad
    # 80%在0.7内通过；100%在1mm内通过
    assert evaluate_accuracy_tiers([0.6] * 8 + [1.4, 2.0])["strictest_passed"] == 0.7
    assert evaluate_accuracy_tiers([0.9, -0.95, 0.8])["strictest_passed"] == 1.0
    # 未知不计入误差，单独报告；全未知 → 不通过
    u = evaluate_accuracy_tiers([0.05, 0.02], n_unknown=2)
    assert u["passed"] and abs(u["unknown_rate"] - 0.5) < 1e-9, u
    assert evaluate_accuracy_tiers([], n_unknown=3)["passed"] is False


def check_hole_is_unknown():
    xyz, part, green = scene()
    xyz[235:246, 315:326] = np.nan                    # 顶盖反光空洞（顶盖半径9px）
    xyz[225:256, 305:336] = np.nan
    r = measure_cap_auto(xyz, part, green)
    assert not r["ok"] and r["height_mm"] is None and "有效深度" in r["reason"], r


def check_ring_not_surrounding():
    xyz, part, green = scene(center=(25, 240), radius=60)        # 紧贴左边缘，环只剩半圈
    r = measure_cap_auto(xyz, part, green)
    assert not r["ok"] and r["height_mm"] is None, r
    assert "截断" in r["reason"], r["reason"]      # 装配体被边缘截断
    xyz, part, green = scene(center=(95, 240), radius=45)       # 未截断但环被边缘/料盘吃掉一半
    green[:, :150] = False
    r = measure_cap_auto(xyz, part, green)
    assert not r["ok"] and r["height_mm"] is None and "没有围住" in r["reason"], r


def check_no_or_multiple_parts():
    xyz, part, green = scene()
    assert measure_cap_auto(xyz, np.zeros_like(part), green)["ok"] is False
    two = part.copy()
    two[50:100, 500:550] = True                       # 另一件相近零件
    xyz2, _, _ = scene()
    r = measure_cap_auto(xyz2, two, green)
    assert not r["ok"] and "多个" in r["reason"], r


def check_outliers_and_residual():
    xyz, part, green = scene()
    vv, uu = np.mgrid[0:H, 0:W]
    spike = ((uu - 320) ** 2 + (vv - 240) ** 2 <= 9 ** 2) & (uu % 5 == 0)
    xyz[..., 2][spike] -= 40.0                        # 顶盖上的飞点
    xyz2 = xyz.copy()
    r = measure_cap_auto(xyz2, part, green)
    assert r["ok"] and r["target_rejected"] > 0 and abs(r["height_mm"] - 68.0) < 2.0, r
    rough, part3, green3 = scene()
    rough[..., 2] += np.random.default_rng(3).normal(0, 4.0, rough.shape[:2])   # 参考面粗糙
    r = measure_cap_auto(rough, part3, green3)
    assert not r["ok"], r


def check_ring_and_plane_functions():
    pts = np.random.default_rng(1).normal(0, 1, (300, 3)) * [30, 30, 0.2] + [0, 0, 400]
    pts[:5, 2] += 80
    f = fit_plane_robust(pts, 2.0, 5, 50)
    assert f["ok"] and f["rms_mm"] < 0.5, f
    assert fit_plane_robust(pts[:10])["ok"] is False
    line = np.column_stack((np.arange(200.0), np.arange(200.0), np.full(200, 400.0)))
    assert fit_plane_robust(line)["ok"] is False      # 共线
    assert reject_outliers_mad([1, 1.1, 0.9, 1.0, 30.0]).tolist() == [True, True, True, True, False]
    hull = np.zeros((H, W), bool)
    hull[200:280, 280:360] = True
    ring = ring_reference_mask(hull, 45)
    assert ring.any() and not (ring & hull).any()
    assert not ring_reference_mask(hull, 45, green_mask=np.zeros((H, W), bool)).any()


def check_position_correction():
    rng = np.random.default_rng(5)
    recs = []
    for _ in range(12):
        u, v = rng.uniform(80, 560), rng.uniform(60, 420)
        du, dv = (u - 320) / 640, (v - 240) / 480
        recs.append((u, v, 68.0 + 0.4 + 2.0 * du - 1.0 * dv + 5.0 * (du * du + dv * dv), 68.0))
    m = fit_position_correction(recs, (640, 480))
    assert m["ok"] and m["rms_after_mm"] < 1e-6 < m["rms_before_mm"], m
    fixed = [apply_position_correction(x[2], x[:2], m) for x in recs]
    assert max(fixed) - min(fixed) < 1e-6                  # 位置相关项被扣掉
    assert abs(np.mean(fixed) - np.mean([x[2] for x in recs])) < 1e-6   # 整体平均读数不被平移
    mv = fit_position_correction(recs, (640, 480), terms=("dv", "dv2"))   # 只含垂直位置的候选模型
    assert mv["ok"] and mv["terms"] == ["dv", "dv2"]
    try:
        fit_position_correction(recs, (640, 480), terms=("bogus",))
        raise AssertionError("应拒绝未知位置项")
    except ValueError:
        pass
    assert fit_position_correction(recs[:3], (640, 480))["ok"] is False
    assert apply_position_correction(None, (1, 1), m) is None
    assert apply_position_correction(float("nan"), (1, 1), m) is None
    assert apply_position_correction(68.0, (1, 1), None) == 68.0


def main():
    for fn in (check_height_position_independent, check_base_disc_does_not_bias_hub, check_cap_ellipse_center, check_cap_tracker_stable_and_moving, check_part_settle_gate, check_part_settle_gate_image_diff, check_accuracy_tiers,
               check_hole_is_unknown,
               check_ring_not_surrounding, check_no_or_multiple_parts,
               check_outliers_and_residual, check_ring_and_plane_functions,
               check_position_correction):
        fn()
        print("  ✓ %s" % fn.__name__)
    print("test_depth_auto 通过（纯函数；非主程序自动测高验收）")


if __name__ == "__main__":
    main()
