# -*- coding: utf-8 -*-
"""A 模块附加判据：舵盘（轮盘组件）8 根辐条逐方位完整性。

口径（2026-12-01 用户看实物后更正，见任务卡 A_舵盘辐条完整性 §1）：
  * 辐条**只能整根拆除**；每根辐条的**圈内段**与**外侧手柄段**同时有才算「有」，
    同时没有才算「缺」，两段互为佐证；
  * 两段矛盾 / 看不清 / 被手套遮挡 → 该方位「未知」，整件不得报完整、也不报缺；
  * 方位编号：从**画面**正上方起顺时针 1～8，跟着画面走，不是零件上的固定编号。

做法（与像素分割解耦，全是纯函数，便于测试 —— AGENTS §3）：
  1) `pixel_masks()`：HSV 阈值出金色掩膜与手套掩膜（阈值全部来自配置）；
  2) `refine_circle()`：在种子圆心附近小范围搜索，使「外圈环」的角向覆盖率最高，
     R 取外圈**外沿**（覆盖率跌破 edge_cov 处）—— 不依赖霍夫圆，避免选到轮毂/环内沿；
  3) 极坐标展开 → 圈内段环带、手柄环带各得一条角向覆盖率曲线；
  4) 两条曲线相加后用 45° 梳齿定相位（8 根辐条共用一个相位）；
  5) 每个梳齿窗口内取两段各自峰值，按 present_min / absent_max 判有/缺/看不清，
     再按口径联合；窗口内手套占比过阈值 → 遮挡。
  6) `SpokeVoter`：单帧只出观测，连续 N 帧一致才确认；未知帧不参与投票。

★ 所有阈值、环带比例都在 `config/spoke_check.yaml`，本文件不硬编码
  （不放 workpiece.yaml 的原因见该文件头：D 冻结了 workpiece.yaml 的 hash）。
★ 开发集只有 2026-12-08 D435 正式工位 38 张（见 ai_测试工具/A舵盘辐条/），不是准确率。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

# 每个方位 / 整件的状态字面量（中文直接给界面和日志用）
PRESENT, MISSING, UNKNOWN = "有", "缺", "未知"
COMPLETE = "完整"
INCOMPLETE = "缺辐条"


@dataclass
class SectorResult:
    """一个方位（1～8）的观测。"""
    position: int                 # 1～8，画面正上方起顺时针
    angle_deg: float              # 该辐条在画面上的方位角（正上方 0°，顺时针为正）
    inner: str                    # 圈内段：有 / 缺 / 未知
    outer: str                    # 手柄段：有 / 缺 / 未知
    inner_val: float              # 窗口内覆盖率峰值（0～1）
    outer_val: float
    glove_frac: float             # 窗口内手套占比
    status: str                   # 联合后：有 / 缺 / 未知
    reason: str = ""              # 未知时写原因
    near_boundary: bool = False   # 方位角离两方位分界线不到 boundary_warn_deg：编号可能差一位


@dataclass
class SpokeCheckResult:
    """单帧结论。status：完整 / 缺辐条 / 未知。"""
    status: str
    missing: List[int] = field(default_factory=list)     # 缺的方位号
    missing_angles: List[float] = field(default_factory=list)  # 缺的辐条方位角（多帧投票用）
    unknown: List[int] = field(default_factory=list)     # 未知的方位号
    reason: str = ""
    center: Optional[Tuple[float, float]] = None
    radius_px: float = 0.0
    ring_cov: float = 0.0
    phase_deg: float = 0.0
    comb_contrast: float = 0.0
    occluded: bool = False                                # 有方位因手套未知
    sectors: List[SectorResult] = field(default_factory=list)

    @property
    def n_missing(self) -> int:
        return len(self.missing)

    def summary(self) -> str:
        if self.status == COMPLETE:
            return "完整（8/8）"
        if self.status == INCOMPLETE:
            edge = [s.position for s in self.sectors if s.status == MISSING and s.near_boundary]
            note = ("；方位 %s 在两方位交界，编号可能差一位" % ",".join(map(str, edge))) if edge else ""
            return "缺 %d 根（方位 %s%s）" % (self.n_missing, ",".join(map(str, self.missing)), note)
        return "未知（%s）" % self.reason


# ───────────────────────────── 配置 ─────────────────────────────

def load_params(spoke_cfg: Mapping[str, Any], workpiece_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """合成判据参数：`config/spoke_check.yaml` 的 `spoke_check:` 段 + workpiece 的手套色域。

    ★ 配置单独成文件而不进 workpiece.yaml：D 开工联检冻结了 workpiece.yaml 的 sha256，
      新增一段就会让主程序拒绝启动（见 spoke_check.yaml 文件头）。
    ★ 手套色域默认**引用** `segment.glove`（只读，不复制数值），保证与 A 分割一致；
      `spoke_check.glove` 里写了同名键才覆盖。
    """
    def _get(cfg, key, default=None):
        try:
            v = cfg.get(key, default)
        except AttributeError:
            v = default
        return default if v is None else v

    sc = dict(_get(spoke_cfg, "spoke_check", {}) or {})
    if not sc:
        raise KeyError("spoke_check.yaml 缺少 spoke_check 段")
    seg_glove = dict(_get(_get(workpiece_cfg, "segment", {}) or {}, "glove", {}) or {})
    glove = {k: seg_glove[k] for k in ("h_min", "h_max", "s_min", "v_min") if k in seg_glove}
    glove.update(dict(sc.get("glove", {}) or {}))
    sc["glove"] = glove
    for k in ("gold", "ring", "bands", "sector"):
        sc[k] = dict(sc.get(k, {}) or {})
    return sc


# ───────────────────────────── 像素 ─────────────────────────────

def pixel_masks(bgr: np.ndarray, p: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (gold float32 0/1, glove float32 0/1)。

    金色：H ≤ h_low_max 或 H ≥ h_high_min（偏红铜色会绕回 180），且 S、V 过下限。
    ★ 不复用 `segment.brass`：D435 工位上轮盘实测 H 4～13，落在 brass.h_min=10 之下；
      任务卡禁止为辐条改分割色域，所以这里单列一套。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    g = p["gold"]
    gold = (((h <= int(g["h_low_max"])) | (h >= int(g["h_high_min"])))
            & (s >= int(g["s_min"])) & (v >= int(g["v_min"])))
    gl = p["glove"]
    glove = ((h >= int(gl["h_min"])) & (h <= int(gl["h_max"]))
             & (s >= int(gl["s_min"])) & (v >= int(gl["v_min"]))).astype(np.uint8)
    d = int(p.get("glove_dilate_px", 0))
    if d > 0:
        glove = cv2.dilate(glove, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
    return gold.astype(np.float32), glove.astype(np.float32)


def _polar(mask: np.ndarray, cx: float, cy: float, radii: np.ndarray,
           step_deg: float) -> np.ndarray:
    """双线性采样极坐标：返回 (len(radii), n_angles)。

    角度约定：θ=0 指向**画面正上方**，顺时针增大（图像 y 轴朝下）。
    """
    th = np.deg2rad(np.arange(0.0, 360.0, float(step_deg)) - 90.0)
    X = (cx + radii[:, None] * np.cos(th)[None, :]).astype(np.float32)
    Y = (cy + radii[:, None] * np.sin(th)[None, :]).astype(np.float32)
    return cv2.remap(mask, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def radial_coverage(mask: np.ndarray, center: Sequence[float], radii: np.ndarray,
                    step_deg: float = 1.0, valid: Optional[np.ndarray] = None) -> np.ndarray:
    """每个半径上的角向覆盖率；`valid` 给出时只在未遮挡的角度上平均。"""
    P = _polar(mask, float(center[0]), float(center[1]), radii, step_deg)
    if valid is None:
        return P.mean(axis=1)
    w = valid.astype(np.float32)
    return (P * w).sum(axis=1) / max(1.0, float(w.sum()))


# ───────────────────────────── 找圆 ─────────────────────────────

def refine_circle(gold: np.ndarray, seed_center: Sequence[float], p: Mapping[str, Any],
                  glove: Optional[np.ndarray] = None
                  ) -> Tuple[Optional[Tuple[float, float]], float, float]:
    """在种子附近搜圆心，返回 (center, R_outer, ring_cov)；找不到返回 (None, 0, cov)。

    评分 = 外圈环所在半径上的最大角向覆盖率（只数未被手套盖住的角度）：
    圆心对了，整圈环落在同一半径上，覆盖率接近 1；偏了就被摊到几条半径上。
    R 取峰值外侧第一个跌破 edge_cov 的半径（线性插值）= 外圈**外沿**。
    """
    rp = p["ring"]
    step = float(p.get("angle_step_deg", 1.0))
    r_lo, r_hi = float(rp["r_search_px"][0]), float(rp["r_search_px"][1])
    radii = np.arange(r_lo, r_hi + 1e-6, float(rp.get("r_step_px", 0.5)))
    span, cstep = float(rp["center_search_px"]), float(rp.get("center_step_px", 0.5))
    # 周围没有手套像素就不必逐圆心采手套（树莓派上省一半时间）
    if glove is not None:
        sx, sy, rr = float(seed_center[0]), float(seed_center[1]), r_hi + span + 2
        y0, y1 = max(0, int(sy - rr)), int(sy + rr) + 1
        x0, x1 = max(0, int(sx - rr)), int(sx + rr) + 1
        if not glove[y0:y1, x0:x1].any():
            glove = None
    best = [-1.0, None, None]

    def _try(cx, cy):
        valid = None
        if glove is not None:
            gp = _polar(glove, cx, cy, radii, step).max(axis=0)
            valid = gp < 0.5
            if valid.mean() < float(rp.get("min_visible_frac", 0.5)):
                return
        cov = radial_coverage(gold, (cx, cy), radii, step, valid)
        k = int(np.argmax(cov))
        if cov[k] > best[0]:
            best[:] = [float(cov[k]), (cx, cy), (cov, k, valid)]

    # 由粗到细：先按 coarse 步长扫全窗口，之后每级步长减半、只在当前最优点 ±上一级步长内细扫，
    # 直到 cstep。粗步长必须小于外圈环宽（~5px）的一半，否则会整个跨过环。
    coarse = max(cstep, float(rp.get("center_coarse_px", 1.0)))
    offs = np.arange(-span, span + 1e-6, coarse)
    for dy in offs:
        for dx in offs:
            _try(float(seed_center[0]) + dx, float(seed_center[1]) + dy)
    stp = coarse
    while best[1] is not None and stp > cstep + 1e-9:
        nxt = max(cstep, stp / 2.0)
        bx, by = best[1]
        fine = np.arange(-stp, stp + 1e-6, nxt)
        for dy in fine:
            for dx in fine:
                if dx or dy:
                    _try(bx + dx, by + dy)
        stp = nxt
    ring_cov, center, extra = best
    ring_cov, center, extra = best
    if center is None or ring_cov < float(rp["ring_min_cov"]):
        return None, 0.0, max(0.0, ring_cov)
    cov, k, _ = extra
    edge = float(rp["edge_cov"])
    R = float(radii[-1])
    for i in range(k, len(radii) - 1):
        if cov[i] >= edge > cov[i + 1]:
            t = (cov[i] - edge) / max(1e-6, cov[i] - cov[i + 1])
            R = float(radii[i] + t * (radii[i + 1] - radii[i]))
            break
    else:
        return None, 0.0, ring_cov          # 外沿没落在搜索范围内：拒判
    return center, R, ring_cov


# ───────────────────────────── 判据本体 ─────────────────────────────

def _smooth_circ(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    k = np.ones(n, np.float32) / n
    pad = n
    xx = np.concatenate([x[-pad:], x, x[:pad]])
    return np.convolve(xx, k, mode="same")[pad:-pad]


def _band(mask: np.ndarray, center, R: float, frac: Sequence[float], p) -> np.ndarray:
    step = float(p.get("angle_step_deg", 1.0))
    n_r = max(2, int(p["bands"].get("n_radii", 6)))
    radii = np.linspace(float(frac[0]) * R, float(frac[1]) * R, n_r)
    return _polar(mask, float(center[0]), float(center[1]), radii, step).mean(axis=0)


def _seg_state(val: float, sec: Mapping[str, Any], which: str) -> str:
    if val >= float(sec["present_min_" + which]):
        return PRESENT
    if val <= float(sec["absent_max_" + which]):
        return MISSING
    return UNKNOWN


def judge_spokes(gold: np.ndarray, glove: np.ndarray, center: Sequence[float],
                 radius_px: float, p: Mapping[str, Any]) -> SpokeCheckResult:
    """纯函数：给定掩膜 + 外圈圆心/外沿半径，逐方位判有/缺/未知。"""
    sec = p["sector"]
    step = float(p.get("angle_step_deg", 1.0))
    n = int(p.get("spokes", 8))
    pitch = 360.0 / n
    res = SpokeCheckResult(status=UNKNOWN, center=(float(center[0]), float(center[1])),
                           radius_px=float(radius_px))
    if radius_px < float(p["r_min_px"]):
        res.reason = "外圈半径 %.1fpx < %.1fpx，分辨率不够，拒判" % (radius_px, float(p["r_min_px"]))
        return res

    sm = max(1, int(round(float(sec.get("smooth_deg", 1.0)) / step)))
    pin = _smooth_circ(_band(gold, center, radius_px, p["bands"]["inner"], p), sm)
    pout = _smooth_circ(_band(gold, center, radius_px, p["bands"]["outer"], p), sm)
    gin = _band(glove, center, radius_px, p["bands"]["inner"], p)
    gout = _band(glove, center, radius_px, p["bands"]["outer"], p)
    gl = np.maximum(gin, gout)

    # 梳齿定相位：两段曲线相加，对每个相位取 n 个齿上的均值；只用未遮挡的齿
    comb = pin + pout
    m = len(comb)
    per = int(round(pitch / step))
    folded = comb[: per * n].reshape(n, per)            # 第 k 行 = 第 k 个齿的同相位样本
    vis = (gl[: per * n].reshape(n, per) < float(sec["occluded_frac"]))
    w = vis.sum(axis=0)
    score = np.where(w > 0, (folded * vis).sum(axis=0) / np.maximum(w, 1), 0.0)
    ph = int(np.argmax(score))
    off = (ph + per // 2) % per                          # 相邻齿正中间 = 背景参考
    res.phase_deg = ph * step
    res.comb_contrast = float(score[ph] - score[off])
    if res.comb_contrast < float(sec["min_comb_contrast"]):
        res.reason = "辐条梳齿对比 %.2f 过低（看不清或大面积遮挡）" % res.comb_contrast
        return res

    half = int(round(float(sec["win_deg"]) / step))
    for k in range(n):
        c = ph + k * per
        idx = np.arange(c - half, c + half + 1) % m
        a = (c * step) % 360.0
        pos = int(np.floor(((a + pitch / 2.0) % 360.0) / pitch)) + 1
        iv, ov, gf = float(pin[idx].max()), float(pout[idx].max()), float(gl[idx].max())
        si, so = _seg_state(iv, sec, "inner"), _seg_state(ov, sec, "outer")
        if gf >= float(sec["occluded_frac"]):
            st, why = UNKNOWN, "手套遮挡"
        elif si == so == PRESENT:
            st, why = PRESENT, ""
        elif si == so == MISSING:
            st, why = MISSING, ""
        elif UNKNOWN in (si, so):
            st, why = UNKNOWN, "看不清（内段%s/外段%s）" % (si, so)
        else:
            st, why = UNKNOWN, "内外段矛盾（内段%s/外段%s）" % (si, so)
        d = (a - pitch / 2.0) % pitch                    # 到最近分界线（22.5°+45°k）的距离
        near = min(d, pitch - d) < float(sec.get("boundary_warn_deg", 0.0))
        res.sectors.append(SectorResult(pos, round(a, 1), si, so, round(iv, 3), round(ov, 3),
                                        round(gf, 3), st, why, near))
    res.sectors.sort(key=lambda s: s.position)
    pos_list = [s.position for s in res.sectors]
    if len(set(pos_list)) != n:                          # 相位恰在两方位分界：编号不唯一
        res.reason = "方位编号冲突（相位落在分界上）"
        return res
    res.missing = [s.position for s in res.sectors if s.status == MISSING]
    res.missing_angles = [s.angle_deg for s in res.sectors if s.status == MISSING]
    res.unknown = [s.position for s in res.sectors if s.status == UNKNOWN]
    res.occluded = any(s.reason == "手套遮挡" for s in res.sectors)
    if res.unknown:
        reasons = sorted({s.reason for s in res.sectors if s.status == UNKNOWN})
        res.reason = "方位 %s：%s" % (",".join(map(str, res.unknown)), "；".join(reasons))
        return res
    if len(res.missing) > int(p.get("max_missing", n - 2)):
        res.reason = "判缺 %d 根，超过上限 %d，疑似定位错" % (len(res.missing), int(p.get("max_missing", n - 2)))
        return res
    res.status = INCOMPLETE if res.missing else COMPLETE
    return res


def check_spokes(bgr: np.ndarray, seed_center: Sequence[float], p: Mapping[str, Any]
                 ) -> SpokeCheckResult:
    """单帧入口：BGR 原图 + 轮盘圆心种子（例如 A 给出的 P3_wheel 掩膜质心）。

    只在种子周围裁一块算掩膜（够装下手柄环带 + 圆心搜索范围），返回的坐标仍是整图坐标。
    """
    rp = p["ring"]
    reach = float(rp["r_search_px"][1]) * float(p["bands"]["outer"][1]) \
        + float(rp["center_search_px"]) + 4.0
    h, w = bgr.shape[:2]
    sx, sy = float(seed_center[0]), float(seed_center[1])
    x0, y0 = max(0, int(sx - reach)), max(0, int(sy - reach))
    x1, y1 = min(w, int(sx + reach) + 1), min(h, int(sy + reach) + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return SpokeCheckResult(status=UNKNOWN, reason="种子圆心在画面外")
    gold, glove = pixel_masks(bgr[y0:y1, x0:x1], p)
    center, R, cov = refine_circle(gold, (sx - x0, sy - y0), p, glove)
    if center is None:
        r = SpokeCheckResult(status=UNKNOWN, ring_cov=cov,
                             reason="找不到外圈（环覆盖率 %.2f）" % cov)
        r.occluded = bool(glove.any())
        return r
    res = judge_spokes(gold, glove, center, R, p)
    res.ring_cov = cov
    res.center = (center[0] + x0, center[1] + y0)
    return res


# ───────────────────────────── 多帧确认 ─────────────────────────────

class SpokeVoter:
    """连续 N 个**有效帧**结论一致才确认。

    * 有效帧 = 单帧 status 为 完整 / 缺辐条。两帧「一致」= 状态相同、缺的根数相同、
      每根缺辐条的**方位角**相差 ≤ angle_tol_deg。
      ★ 不比方位号：缺的辐条正好压在两方位分界线（22.5°+45°k）上时，
        方位号会在相邻两位之间跳（开发集 miss1_03 实测 68.0° vs 分界 67.5°），
        按方位号投票就永远确认不了。
    * 未知帧（手套遮挡、看不清、拒判）**不参与投票**，也不打断计数；
      但连续未知超过 `max_unknown_gap` 帧就清零（画面状态可能已变，比如换件）。
    * 确认后输出保持，直到新的结论再次连续 N 帧确认。
    """

    def __init__(self, confirm_frames: int, max_unknown_gap: int, angle_tol_deg: float = 15.0):
        self.n = max(1, int(confirm_frames))
        self.gap = max(0, int(max_unknown_gap))
        self.tol = float(angle_tol_deg)
        self.reset()

    def reset(self) -> None:
        self._last: Optional[SpokeCheckResult] = None
        self._run = 0
        self._unknown_run = 0
        self.confirmed: Optional[SpokeCheckResult] = None

    def update(self, r: SpokeCheckResult) -> Optional[SpokeCheckResult]:
        if r.status == UNKNOWN:
            self._unknown_run += 1
            if self._unknown_run > self.gap:
                self._last, self._run = None, 0
            return self.confirmed
        self._unknown_run = 0
        if self._last is not None and self._same(self._last, r):
            self._run += 1
        else:
            self._run = 1
        self._last = r
        if self._run >= self.n:
            self.confirmed = r
        return self.confirmed

    def _same(self, a: SpokeCheckResult, b: SpokeCheckResult) -> bool:
        if a.status != b.status or a.n_missing != b.n_missing:
            return False
        left = list(b.missing_angles)
        for x in a.missing_angles:                    # 贪心配对（最多几根，够用）
            ds = [abs((x - y + 180.0) % 360.0 - 180.0) for y in left]
            if not ds or min(ds) > self.tol:
                return False
            left.pop(int(np.argmin(ds)))
        return True


def draw_result(bgr: np.ndarray, r: SpokeCheckResult, p: Mapping[str, Any]) -> np.ndarray:
    """调试叠加图（离线评估用；界面显示归 F 模块）。"""
    out = bgr.copy()
    if r.center is None or r.radius_px <= 0:
        return out
    cx, cy, R = r.center[0], r.center[1], r.radius_px
    cv2.circle(out, (int(round(cx)), int(round(cy))), int(round(R)), (0, 0, 255), 1)
    col = {PRESENT: (0, 200, 0), MISSING: (0, 0, 255), UNKNOWN: (0, 200, 255)}
    rin = p["bands"]["inner"][0] * R
    rout = p["bands"]["outer"][1] * R
    for s in r.sectors:
        t = np.deg2rad(s.angle_deg - 90.0)
        p0 = (int(cx + rin * np.cos(t)), int(cy + rin * np.sin(t)))
        p1 = (int(cx + rout * np.cos(t)), int(cy + rout * np.sin(t)))
        cv2.line(out, p0, p1, col[s.status], 1)
        lt = (int(cx + (rout + 6) * np.cos(t)) - 3, int(cy + (rout + 6) * np.sin(t)) + 3)
        cv2.putText(out, str(s.position), lt, cv2.FONT_HERSHEY_SIMPLEX, 0.3, col[s.status], 1)
    return out
