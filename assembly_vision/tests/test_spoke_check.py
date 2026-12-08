# -*- coding: utf-8 -*-
"""舵盘辐条逐方位完整性（core/spoke_check.py）测试。

固定样本：tests/data/spoke_d435/*.png —— 2026-12-08 D435 正式工位（640x480）原图裁成
128x128 小图，来源与原图 SHA256 见同目录 samples.json。阈值就在这批图上定的（开发集），
所以这里只钉「行为」：判完整/缺几根/哪个方位/遮挡未知/矛盾未知/拒判/多帧投票。

方位约定：画面正上方起顺时针 1～8。
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import check, wp_config                          # noqa: E402

from assemvision.core import spoke_check as sc                # noqa: E402
from assemvision.imgio import imread_safe                     # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "spoke_d435")


def _load(name):
    meta = json.load(open(os.path.join(DATA, "samples.json"), encoding="utf-8"))[name]
    img = imread_safe(os.path.join(DATA, name + ".png"))
    assert img is not None, "样本读不到：%s" % name
    c = meta["center_in_crop"] or [64.0, 64.0]
    # 种子故意偏 2px，模拟「P3_wheel 质心」与真圆心的偏差
    return img, (c[0] + 2.0, c[1] - 2.0)


def _rotate(img, center, deg_cw):
    """绕 center 顺时针转 deg_cw 度（cv2 正角度是逆时针）。"""
    M = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), -float(deg_cw), 1.0)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def test_real_samples(p):
    print("\n[1] 真机样本：完整 / 缺 1 / 缺 2（相邻、不相邻）")
    for name, status, missing in [("full_01", sc.COMPLETE, []), ("full_05", sc.COMPLETE, []),
                                  ("miss1_01", sc.INCOMPLETE, [1]),
                                  ("miss2adj_02", sc.INCOMPLETE, [6, 7]),
                                  ("miss2gap_04", sc.INCOMPLETE, [1, 3])]:
        img, seed = _load(name)
        r = sc.check_spokes(img, seed, p)
        print("   %-12s -> %s  R=%.2f comb=%.2f" % (name, r.summary(), r.radius_px, r.comb_contrast))
        check(r.status == status and r.missing == missing,
              "%s 判 %s 缺%s" % (name, status, missing))
        check(29.0 <= r.radius_px <= 32.0, "%s 外沿半径落在实测 29~32px" % name)


def test_boundary(p):
    print("\n[2b] 缺辐条压在方位分界线上 → 根数不变、结论注明可能差一位")
    img, seed = _load("miss1_01")
    r0 = sc.check_spokes(img, seed, p)
    a0 = r0.missing_angles[0]
    rot = _rotate(img, seed, 67.5 - a0)                # 把缺的那根转到 67.5°（方位 2/3 分界）
    r = sc.check_spokes(rot, seed, p)
    print("   %s" % r.summary())
    check(r.status == sc.INCOMPLETE and r.n_missing == 1 and r.missing[0] in (2, 3),
          "分界线上仍判缺 1 根，方位为 2 或 3")
    check("可能差一位" in r.summary(), "结论注明编号可能差一位")
    check("可能差一位" not in r0.summary(), "离分界远时不加注")


def test_rotation(p):
    print("\n[2] 旋转：完整件转任意角仍完整；缺件方位跟着画面走")
    img, seed = _load("full_01")
    for deg in (10, 22, 33, 45, 70):
        r = sc.check_spokes(_rotate(img, seed, deg), seed, p)
        check(r.status == sc.COMPLETE, "完整件顺时针转 %d° 仍判完整（%s）" % (deg, r.summary()))
    img, seed = _load("miss1_01")
    r = sc.check_spokes(_rotate(img, seed, 90), seed, p)
    check(r.status == sc.INCOMPLETE and r.missing == [3],
          "缺 1 根（方位 1）顺时针转 90° → 方位 3（%s）" % r.summary())
    r = sc.check_spokes(_rotate(img, seed, 180), seed, p)
    check(r.missing == [5], "转 180° → 方位 5（%s）" % r.summary())


def test_glove(p):
    print("\n[3] 手套遮挡 → 未知，不报完整也不报缺")
    img, seed = _load("glove_01")
    r = sc.check_spokes(img, seed, p)
    print("   glove_01 -> %s" % r.summary())
    check(r.status == sc.UNKNOWN and r.occluded, "部分遮挡判未知且标记遮挡")
    check(r.missing == [], "被盖住的方位没有被当成缺（内外段数值都是 0）")
    check(set(r.unknown) == {4, 5, 6, 7}, "未知方位 = 手套盖住的 4~7")
    img, seed = _load("glove_03")
    r = sc.check_spokes(img, seed, p)
    print("   glove_03 -> %s" % r.summary())
    check(r.status == sc.UNKNOWN, "大面积遮挡：找不到外圈也判未知")


def test_contradiction(p):
    print("\n[4] 内外段矛盾 → 该方位未知")
    img, seed = _load("full_01")
    gold, glove = sc.pixel_masks(img, p)
    center, R, _ = sc.refine_circle(gold, seed, p, glove)
    base = sc.judge_spokes(gold, glove, center, R, p)
    s1 = [s for s in base.sectors if s.position == 1][0]
    # 只抹掉方位 1 的手柄段（掩膜层面），圈内段保留
    g2 = gold.copy()
    t = np.deg2rad(s1.angle_deg - 90.0)
    for rr in np.arange(p["bands"]["outer"][0] * R - 2, p["bands"]["outer"][1] * R + 4, 0.5):
        cv2.circle(g2, (int(round(center[0] + rr * np.cos(t))), int(round(center[1] + rr * np.sin(t)))),
                   4, 0, -1)
    r = sc.judge_spokes(g2, glove, center, R, p)
    s = [x for x in r.sectors if x.position == 1][0]
    print("   方位1 内段=%s(%.2f) 外段=%s(%.2f) -> %s %s" % (s.inner, s.inner_val, s.outer,
                                                         s.outer_val, s.status, s.reason))
    check(s.inner == sc.PRESENT and s.outer == sc.MISSING, "构造出内有外无")
    check(s.status == sc.UNKNOWN and "矛盾" in s.reason, "矛盾方位判未知")
    check(r.status == sc.UNKNOWN and r.missing == [], "整件未知，不报完整也不报缺")


def test_too_small(p):
    print("\n[5] R 过小 → 拒判")
    img, seed = _load("full_01")
    small = cv2.resize(img, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)
    r = sc.check_spokes(small, (seed[0] * 0.8, seed[1] * 0.8), p)
    print("   缩到 0.8 倍 -> R=%.2f  %s" % (r.radius_px, r.summary()))
    check(r.status == sc.UNKNOWN and "拒判" in r.reason, "R<r_min_px 判未知（拒判）")
    gold, glove = sc.pixel_masks(img, p)
    r = sc.judge_spokes(gold, glove, seed, float(p["r_min_px"]) - 0.1, p)
    check(r.status == sc.UNKNOWN and "拒判" in r.reason, "纯函数入口同样拒判")


def test_blank(p):
    print("\n[6] 空槽 / 只有圈没有辐条 → 未知，不报缺 8 根")
    img = np.full((128, 128, 3), (60, 55, 50), np.uint8)
    r = sc.check_spokes(img, (64, 64), p)
    check(r.status == sc.UNKNOWN, "空槽找不到外圈 → 未知（%s）" % r.reason)
    cv2.circle(img, (64, 64), 28, (60, 140, 200), 5)      # 只画一个金色圆环
    r = sc.check_spokes(img, (64, 64), p)
    check(r.status == sc.UNKNOWN and r.missing == [], "只有圆环：梳齿对比过低 → 未知（%s）" % r.reason)


def test_voter(p):
    print("\n[7] 多帧确认：连续 N 个有效帧一致才输出；未知帧不投票")
    n = int(p["confirm_frames"])
    v = sc.SpokeVoter(n, int(p["max_unknown_gap"]), float(p["vote_angle_tol_deg"]))
    full = sc.SpokeCheckResult(status=sc.COMPLETE)
    miss = sc.SpokeCheckResult(status=sc.INCOMPLETE, missing=[3], missing_angles=[90.0])
    unk = sc.SpokeCheckResult(status=sc.UNKNOWN, reason="手套遮挡", occluded=True)
    for _ in range(n - 1):
        v.update(miss)
    check(v.confirmed is None, "前 %d 帧缺 1 根：未确认" % (n - 1))
    v.update(unk)
    v.update(unk)
    check(v.confirmed is None, "中间夹未知帧：不确认也不打断")
    out = v.update(miss)
    check(out is not None and out.missing == [3], "第 %d 个有效帧一致 → 确认缺 1 根（方位 3）" % n)
    for _ in range(n - 1):
        v.update(full)
    check(v.confirmed.status == sc.INCOMPLETE, "换成完整未满 N 帧：保持上次确认")
    v.update(full)
    check(v.confirmed.status == sc.COMPLETE, "满 N 帧 → 改确认完整")
    v.reset()
    for _ in range(n - 1):
        v.update(full)
    for _ in range(int(p["max_unknown_gap"]) + 1):
        v.update(unk)
    v.update(full)
    check(v.confirmed is None, "连续未知超过 gap 帧：计数清零")

    print("   分界线上的辐条：方位号 2/3 来回跳，但角度一致 → 照样确认")
    v.reset()
    for i in range(n):
        pos, ang = (2, 67.0) if i % 2 else (3, 68.0)
        v.update(sc.SpokeCheckResult(status=sc.INCOMPLETE, missing=[pos], missing_angles=[ang]))
    check(v.confirmed is not None and v.confirmed.n_missing == 1, "按角度投票：交界抖动不妨碍确认")
    v.reset()
    for i in range(n):
        ang = 90.0 if i % 2 else 135.0                 # 真换了一根（差 45°）
        v.update(sc.SpokeCheckResult(status=sc.INCOMPLETE, missing=[3], missing_angles=[ang]))
    check(v.confirmed is None, "角度差 45°（不是同一根）不算一致")


def test_config(p):
    print("\n[8] 配置")
    wp = wp_config()
    seg_glove = wp["segment"]["glove"]
    check(all(p["glove"][k] == seg_glove[k] for k in ("h_min", "h_max", "s_min", "v_min")),
          "手套色域引用 segment.glove（未复制数值）")
    check((360.0 / float(p["angle_step_deg"])) % int(p["spokes"]) == 0, "角度步长能整除辐条数")
    b = p["bands"]
    check(0.47 < b["inner"][0] < b["inner"][1] < 0.81 and 1.0 < b["outer"][0] < b["outer"][1],
          "内段环带在轮毂外沿(0.47R)与外圈内沿(0.81R)之间，手柄环带在外圈之外")


def _spoke_cfg():
    from assemvision.config import load_config
    return load_config(os.path.join(os.path.dirname(DATA), "..", "..", "config", "spoke_check.yaml"))


def test_frozen_hash():
    print("\n[9] 不碰 D 冻结的 workpiece.yaml")
    import hashlib
    import yaml
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    wp = os.path.join(root, "config", "workpiece.yaml")
    pc = yaml.safe_load(open(os.path.join(root, "config", "prestart_check.yaml"), encoding="utf-8"))
    frozen = pc["identity"]["workpiece_sha256"]
    check(hashlib.sha256(open(wp, "rb").read()).hexdigest() == frozen,
          "workpiece.yaml 的 sha256 仍等于 prestart_check 冻结值")
    check("spoke_check" not in wp_config(), "spoke_check 配置不在 workpiece.yaml 里")


def main() -> int:
    p = sc.load_params(_spoke_cfg(), wp_config())
    test_real_samples(p)
    test_rotation(p)
    test_boundary(p)
    test_glove(p)
    test_contradiction(p)
    test_too_small(p)
    test_blank(p)
    test_voter(p)
    test_config(p)
    test_frozen_hash()
    print("\n舵盘辐条完整性测试全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
