# -*- coding: utf-8 -*-
"""B 模块：D435 原生深度/三维法向高度，以及保留的旧双目兼容算法。

当前 D435 使用 NativeHeightEstimator，显式选择裸桌面参考区和目标顶面区。
以下 B=120mm、视差和 work_scale 的说明仅适用于旧 HBV 双目路径。

B=120mm 长基线 → 精度好，但近距离视差很大：
    1280x960 下 30cm 处视差约 395 px，超出 StereoBM 的 256 上限
    640x480 下只有 197 px，40-50cm 时是 118-148 px → 用 numDisparities=160 刚好
所以深度一律在 work_scale（默认 0.5）上算。

★ 明确不做的事：判「顶盖是否拧紧」（行程 1-2 mm，与深度噪声同量级）。
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from ..config import Config


def native_depth_mm(raw: np.ndarray, meters_per_unit: float) -> np.ndarray:
    """SDK Z16 -> 毫米；0、负数和非有限值始终表示无观测。"""
    if raw.ndim != 2 or not np.isfinite(meters_per_unit) or meters_per_unit <= 0:
        raise ValueError("原生深度必须是二维数组，depth_scale 必须为正数")
    out = raw.astype(np.float32) * (1000.0 * meters_per_unit)
    out[~np.isfinite(out) | (raw <= 0)] = np.nan
    return out


class NativeHeightEstimator:
    """仅处理数组的 B 模块：显式桌面参考区 -> 三维平面 -> 法向高度。

    points_mm 必须来自 SDK 对同一对齐深度帧的反投影，不能套旧相机内参。
    ★ 参考区只能包含裸桌面；目标区选约定表面的同一小片，避开孔洞/背景/手。
    正常装配也可能倾斜；局部代表高度不能当整片轮盘统一高度。
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.min_points = int(cfg.get("native_depth.min_points"))
        self.min_ratio = float(cfg.get("native_depth.min_valid_ratio"))
        self.min_z = float(cfg.get("native_depth.min_distance_mm"))
        self.max_z = float(cfg.get("native_depth.max_distance_mm"))
        self.residual_limit = float(cfg.get("native_depth.max_plane_residual_mm"))
        self.spread_limit = float(cfg.get("native_depth.max_height_spread_mm"))
        self.max_points = int(cfg.get("native_depth.max_fit_points"))
        self.iterations = int(cfg.get("native_depth.fit_iterations"))
        if (self.min_points < 3 or self.max_points < self.min_points
                or not 0 < self.min_ratio <= 1 or self.min_z <= 0
                or self.max_z <= self.min_z or self.residual_limit <= 0
                or self.spread_limit <= 0 or self.iterations < 1):
            raise ValueError("原生深度质量参数无效")

    def measure_frame(self, frame):
        """运行时绑定设备和对齐内参；缺少本机标定时拒用旧基线。"""
        if frame is None or frame.depth_points_mm is None:
            return dict(ok=False, height_mm=None, reason="本帧没有原生深度")
        if frame.depth_profile != self.cfg.get("native_depth.profile", None):
            return dict(ok=False, height_mm=None, reason="深度设备/内参与标定不匹配")
        ref = self.cfg.get("native_depth.reference_rect", None)
        target = self.cfg.get("native_depth.target_rect", None)
        if ref is None or target is None:
            return dict(ok=False, height_mm=None, reason="尚未选择桌面参考区和目标区")
        shape = frame.depth_points_mm.shape[:2]
        return self.measure(frame.depth_points_mm, rectangle_mask(shape, ref), rectangle_mask(shape, target))

    def measure(self, points_mm, reference_mask, target_mask):
        """失败返回 ok=False 和原因，绝不沿用上次高度。"""
        result = dict(ok=False, height_mm=None, reason="")
        xyz = np.asarray(points_mm)
        ref, target = np.asarray(reference_mask, bool), np.asarray(target_mask, bool)
        if xyz.ndim != 3 or xyz.shape[2] != 3 or ref.shape != xyz.shape[:2] or target.shape != ref.shape:
            raise ValueError("三维点与参考/目标掩膜尺寸不一致")
        if np.any(ref & target):
            result["reason"] = "参考区与目标区重叠"
            return result
        valid = np.isfinite(xyz).all(axis=2) & (xyz[..., 2] >= self.min_z) & (xyz[..., 2] <= self.max_z)
        for name, mask in (("reference", ref), ("target", target)):
            count = int(np.count_nonzero(mask & valid))
            ratio = count / max(1, int(mask.sum()))
            result[name + "_points"] = count
            result[name + "_valid_ratio"] = ratio
            if count < self.min_points or ratio < self.min_ratio:
                result["reason"] = name + " 有效深度不足"
                return result
        pts = xyz[ref & valid].astype(np.float64)
        if len(pts) > self.max_points:
            pts = pts[np.linspace(0, len(pts) - 1, self.max_points, dtype=int)]
        original = pts.copy()
        # Z = ax + by + c 是三维平面；不同于旧版 Z = au + bv + c。
        # 显式参考区使工件不参与拟合，残差按法向毫米计。
        for _ in range(self.iterations):
            A = np.column_stack((pts[:, :2], np.ones(len(pts))))
            abc, _, rank, _ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
            if rank < 3:
                result["reason"] = "参考点共线，无法拟合桌面"
                return result
            normal = np.array([-abc[0], -abc[1], 1.0])
            length = np.linalg.norm(normal)
            normal /= length
            offset = float(abc[2] / length)
            residuals = original @ normal - offset
            mad = float(np.median(np.abs(residuals - np.median(residuals))))
            keep = np.abs(residuals - np.median(residuals)) <= max(self.residual_limit, 3.0 * mad)
            if int(keep.sum()) < self.min_points or float(keep.mean()) < self.min_ratio:
                result["reason"] = "桌面参考内点不足"
                return result
            pts = original[keep]
        # 最后一次筛选后重新拟合，避免使用上一轮系数。
        A = np.column_stack((pts[:, :2], np.ones(len(pts))))
        abc, _, rank, _ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
        if rank < 3:
            result["reason"] = "桌面参考退化"
            return result
        normal = np.array([-abc[0], -abc[1], 1.0])
        length = np.linalg.norm(normal)
        normal /= length
        offset = float(abc[2] / length)
        rms = float(np.sqrt(np.mean((pts @ normal - offset) ** 2)))
        result.update(plane_normal=normal.tolist(), plane_offset_mm=offset,
                      plane_rms_mm=rms, reference_inliers=int(len(pts)))
        if rms > self.residual_limit:
            result["reason"] = "桌面平面残差超限"
            return result
        heights = offset - xyz[target & valid].astype(np.float64) @ normal
        spread = float(np.percentile(heights, 90) - np.percentile(heights, 10))
        result["height_spread_mm"] = spread
        if spread > self.spread_limit:
            result["reason"] = "目标高度散布超限，请缩小同一表面测区并避开孔洞、背景和手"
            return result
        result.update(ok=True, height_mm=float(np.median(heights)), reason="ok")
        return result


def rectangle_mask(shape, rect):
    """彩色全分辨率像素矩形 [x,y,w,h]；越界拒绝，避免静默裁剪。"""
    if len(rect) != 4 or any(not np.isfinite(v) or int(v) != v for v in rect):
        raise ValueError("ROI 必须为四个整数")
    x, y, w, h = map(int, rect)
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > shape[1] or y + h > shape[0]:
        raise ValueError("ROI 越界或为空")
    mask = np.zeros(shape[:2], bool)
    mask[y:y+h, x:x+w] = True
    return mask


def compare_native_height(height_mm, baseline_mm, tolerance_mm):
    """纯高度判据：None 表示未知，不能把空洞当作缺立柱。"""
    if not np.isfinite(tolerance_mm) or tolerance_mm <= 0:
        raise ValueError("高度容差必须为正数")
    if height_mm is None or baseline_mm is None:
        return None
    if not np.isfinite(height_mm) or not np.isfinite(baseline_mm):
        return None
    return bool(abs(height_mm - baseline_mm) <= tolerance_mm)


def _as_dist(d) -> np.ndarray:
    """把畸变系数整理成 OpenCV 5.0 要求的 (1,N) 二维数组。

    ★ 为什么需要：stereoRectify 在 OpenCV 5.0 里对 1-D 的畸变系数会报
        cv2.error: (-215:Assertion failed) a_size.width == len in cv::gemm
      而 YAML/JSON 只能存成一维列表，读回来必然是 1-D，所以必须在这里 reshape。
    """
    a = np.asarray(d, dtype=np.float64).ravel()
    if a.size == 0:
        a = np.zeros(5, dtype=np.float64)
    return a.reshape(1, -1)


def _as_vec31(t) -> np.ndarray:
    """把平移向量整理成 OpenCV 5.0 要求的 (3,1) 列向量。

    ★★ 这是最容易踩的坑（实测三种形状的表现）：
        T shape=(3,)    -> stereoRectify ✗  断言失败 a_size.width == len in cv::gemm
        T shape=(3,1)   -> stereoRectify ✓
      1-D 的 T 在 OpenCV 4.x 能过，5.0 不行。而 YAML 读回来必然是 1-D，
      所以**必须在代码里 reshape**。
    """
    a = np.asarray(t, dtype=np.float64).ravel()
    if a.size == 0:
        a = np.zeros(3, dtype=np.float64)
    return a.reshape(3, 1)


class DepthEstimator:
    def __init__(self, cam_cfg: Config, calib: Optional[Config] = None) -> None:
        self.cam = cam_cfg
        self.calib = calib
        self.scale = float(cam_cfg.get("depth.work_scale", 0.5))
        self.num_disp = int(cam_cfg.get("depth.num_disparities", 160))
        self.block = int(cam_cfg.get("depth.block_size", 15))
        self.min_valid = float(cam_cfg.get("depth.min_valid_ratio", 0.2))
        self.enabled = bool(cam_cfg.get("depth.enabled", True))

        self.matcher = None
        self.map1_l = self.map2_l = self.map1_r = self.map2_r = None
        self.fx = 0.0
        self.baseline_mm = 0.0
        self.out_size: Tuple[int, int] = (0, 0)
        self.ready = False

    # ── 初始化 ────────────────────────────────────────────────
    def setup(self) -> bool:
        if not self.enabled:
            return False
        if self.calib is None or "stereo" not in self.calib.data:
            print("[depth] 没有双目标定结果，深度功能关闭（先跑 calib/c2_stereo.py）")
            return False
        st = self.calib.get("stereo")
        try:
            K1 = np.asarray(st["K_left"], dtype=np.float64).reshape(3, 3)
            K2 = np.asarray(st["K_right"], dtype=np.float64).reshape(3, 3)
            R = np.asarray(st["R"], dtype=np.float64).reshape(3, 3)
            T = _as_vec31(st["T"])          # ★ 必须 (3,1)，1-D 在 5.0 下会崩
            W, H = [int(v) for v in st["image_size"]]
            # ★★ 畸变系数必须是 (1,N) 二维，不能是 1-D！
            #   OpenCV 5.0 的 stereoRectify 对 1-D 的 D 会触发
            #     cv2.error: (-215:Assertion failed) a_size.width == len in cv::gemm
            #   实测对比（同一组参数）：
            #     D shape=(1,5) -> ✓ 成功
            #     D shape=(5,)  -> ✗ 断言失败
            #   而 YAML/JSON 存不了 (1,5)，读回来必然是 1-D 列表，
            #   所以**必须在代码里 reshape**，不能指望文件里存对。
            #   （早期把 D 存成 .ravel() 的结果，标定文件看着没问题但一跑就崩）
            D1 = _as_dist(st["D_left"])
            D2 = _as_dist(st["D_right"])
        except Exception as e:  # noqa: BLE001
            print("[depth] 标定文件字段不全:", e)
            return False

        self.baseline_mm = float(np.linalg.norm(T)) or float(st.get("baseline_mm", 0.0))
        w = int(round(W * self.scale))
        h = int(round(H * self.scale))

        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
            K1, D1, K2, D2, (W, H), R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)

        # 直接在缩放后的分辨率上生成映射表：把新内参的焦距/主点按比例缩小
        P1s = P1.copy()
        P2s = P2.copy()
        P1s[0, 0] *= self.scale; P1s[0, 2] *= self.scale
        P1s[1, 1] *= self.scale; P1s[1, 2] *= self.scale
        P2s[0, 0] *= self.scale; P2s[0, 2] *= self.scale
        P2s[1, 1] *= self.scale; P2s[1, 2] *= self.scale

        self.map1_l, self.map2_l = cv2.initUndistortRectifyMap(K1, D1, R1, P1s, (w, h), cv2.CV_32FC1)
        self.map1_r, self.map2_r = cv2.initUndistortRectifyMap(K2, D2, R2, P2s, (w, h), cv2.CV_32FC1)
        self.fx = float(P1s[0, 0])
        self.out_size = (w, h)
        self.Q = Q

        # ★ 匹配器选择：默认 SGBM。
        #   实测（绿幕工位、黑色 3D 打印料盘）StereoBM 在料盘区只有 9% 有效像素、
        #   视差散布高达 75 px（纯噪声），过不了 min_valid_ratio 闸门 → 深度整帧被丢。
        #   根因是料盘表面几乎无纹理（Lap 方差 156，只有整幅的 6%），
        #   局部块匹配器无料可比；SGBM 靠半全局平滑把料盘区有效像素提到 46%、散布降到 6.6 px。
        kind = str(self.cam.get("depth.matcher", "sgbm")).lower()
        if kind in ("bm", "stereobm"):
            self.matcher = cv2.StereoBM_create(numDisparities=self.num_disp,
                                               blockSize=self.block)
            self.matcher.setMinDisparity(0)
            self.matcher.setTextureThreshold(10)
            self.matcher.setSpeckleWindowSize(100)
            self.matcher.setSpeckleRange(4)
        else:
            self.matcher = cv2.StereoSGBM_create(
                minDisparity=0, numDisparities=self.num_disp, blockSize=self.block,
                P1=8 * self.block * self.block, P2=32 * self.block * self.block,
                disp12MaxDiff=1, uniquenessRatio=10,
                speckleWindowSize=300, speckleRange=4)
        self.matcher_kind = "bm" if kind in ("bm", "stereobm") else "sgbm"
        self.ready = True
        print("[depth] 就绪：匹配器 %s，基线 %.1f mm，输出 %dx%d，fx=%.1f，视差档数 %d"
              % (self.matcher_kind.upper(), self.baseline_mm, w, h, self.fx, self.num_disp))
        return True

    # ── 计算 ──────────────────────────────────────────────────
    def compute(self, left_bgr: np.ndarray, right_bgr: np.ndarray
                ) -> Optional[np.ndarray]:
        """返回深度图（mm，float32，无效处为 nan）。"""
        if not self.ready or left_bgr is None or right_bgr is None:
            return None
        gl = cv2.remap(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY), self.map1_l, self.map2_l,
                       cv2.INTER_LINEAR)
        gr = cv2.remap(cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY), self.map1_r, self.map2_r,
                       cv2.INTER_LINEAR)
        disp = self.matcher.compute(gl, gr).astype(np.float32) / 16.0
        valid = disp > 0.5
        if float(valid.mean()) < self.min_valid:
            return None
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = np.where(valid, self.fx * self.baseline_mm / np.maximum(disp, 1e-6),
                             np.nan)
        return depth.astype(np.float32)

    # ── 高度图与读取 ──────────────────────────────────────────
    @staticmethod
    def fit_plane(depth: np.ndarray, mask: Optional[np.ndarray] = None,
                  iters: int = 3) -> Optional[Tuple[float, float, float]]:
        """拟合 Z = a*u + b*v + c（深度平面）。用迭代最小二乘剔除离群点。"""
        h, w = depth.shape[:2]
        vv, uu = np.mgrid[0:h, 0:w]
        sel = np.isfinite(depth)
        if mask is not None:
            sel &= (mask > 0)
        if int(sel.sum()) < 50:
            return None
        u = uu[sel].astype(np.float64); v = vv[sel].astype(np.float64)
        z = depth[sel].astype(np.float64)
        abc = np.array([0.0, 0.0, float(np.median(z))])
        for _ in range(max(1, iters)):
            A = np.stack([u, v, np.ones_like(u)], axis=1)
            abc, *_ = np.linalg.lstsq(A, z, rcond=None)
            resid = z - A @ abc
            s = float(np.median(np.abs(resid))) * 3.0 + 1e-6
            keep = np.abs(resid) < max(s, 3.0)
            if keep.sum() < 50:
                break
            u, v, z = u[keep], v[keep], z[keep]
        return float(abc[0]), float(abc[1]), float(abc[2])

    @staticmethod
    def height_map(depth: np.ndarray, plane: Tuple[float, float, float]) -> np.ndarray:
        """h = 平面深度 − 实测深度（正值 = 比平面更靠近相机，即更高）。"""
        h, w = depth.shape[:2]
        vv, uu = np.mgrid[0:h, 0:w]
        z_plane = plane[0] * uu + plane[1] * vv + plane[2]
        return (z_plane - depth).astype(np.float32)

    @staticmethod
    def height_at(hmap: np.ndarray, center_px: Tuple[float, float],
                  radius_px: float) -> Optional[float]:
        """取圆盘区域内的中值高度（mm）。中值比均值抗空洞与离群点。"""
        h, w = hmap.shape[:2]
        cx, cy = float(center_px[0]), float(center_px[1])
        r = max(1.0, float(radius_px))
        x0, x1 = int(max(0, cx - r)), int(min(w, cx + r + 1))
        y0, y1 = int(max(0, cy - r)), int(min(h, cy + r + 1))
        if x1 <= x0 or y1 <= y0:
            return None
        sub = hmap[y0:y1, x0:x1]
        vv, uu = np.mgrid[y0:y1, x0:x1]
        sel = ((uu - cx) ** 2 + (vv - cy) ** 2) <= r * r
        vals = sub[sel & np.isfinite(sub)]
        if vals.size < 20:
            return None
        return float(np.median(vals))


# ════════════════════════════════════════════════════════════════════
# 2026-12-03 B 深度自动化：自动定位顶盖测区 + 环形参考面 + 位置修正（纯函数）
# ★ 只处理数组，不碰相机/主程序；失败一律返回 ok=False 与原因，绝不沿用历史位置。
# ★ 测量表面仍是 cap_region（顶盖相对周围绿垫的局部代表高度），不是轮盘顶面，
#   也不代表紧固合格。
# ════════════════════════════════════════════════════════════════════
AUTO_CAP_DEFAULTS = dict(
    min_part_area_px=400,        # 装配体外形最小面积
    max_second_ratio=0.35,       # 第二大连通域/最大连通域 > 此值 → 视为多件，未知
    border_margin_px=2,          # 装配体外形贴到画面边缘 → 被截断，质心不可信
    cap_r_min_fraction=0.30, cap_r_max_fraction=0.62,   # 顶盖半径/（去底座后）装配体等效半径
    cap_search_fraction=0.5,     # 顶盖中心离「轮圈圆盘中心」不超过 此比例×轮圈半径（斜视时顶盖相对轮圈会错位约10px）
    cap_interior_edge_weight=30.0,  # 圆内部边缘密度惩罚：顶盖内部光滑，轮辐交叉处不光滑
    cap_min_edge_points=30, cap_min_sectors=6, cap_min_axis_ratio=0.55,
    cap_max_center_shift=0.5,    # 椭圆中心与Hough圆心偏差上限（×Hough半径）
    cap_target_fraction=0.5,     # 测区半径 = 该比例×顶盖椭圆短半轴；小一点对圆心偏几px不敏感（避开侧壁）
    handle_open_fraction=0.45,   # 去把手：开运算核直径 = 该比例×装配体等效半径
    high_fraction=0.6,           # 二次定位：只保留高度 ≥ 该比例×P90 的零件像素（去掉贴桌的底座圆盘）
    hub_fraction=0.20,           # 顶盖测区半径 = 该比例 × 装配体等效半径
    min_hub_radius_px=4.0,
    ring_gap_fraction=0.12,      # 环形参考与装配体外形的间隙（×等效半径）
    ring_width_fraction=0.35,    # 环宽（×等效半径）
    min_gap_px=3, min_ring_px=6,
    min_ring_points=120, min_target_points=30,
    min_target_ratio=0.5,        # 测区内有效深度点比例
    min_sectors=6, sector_count=8, min_sector_points=8,   # 参考必须「围住」目标
    min_z_mm=150.0, max_z_mm=1000.0,
    max_plane_rms_mm=1.5, fit_iterations=5, max_fit_points=4000,
    target_mad_k=3.0, max_target_spread_mm=4.0,
)


def _params(overrides):
    p = dict(AUTO_CAP_DEFAULTS)
    if overrides:
        unknown = set(overrides) - set(p)
        if unknown:
            raise ValueError("未知自动测高参数：%s" % sorted(unknown))
        p.update(overrides)
    return p


def locate_part_center(part_mask, params=None, exclude_mask=None, check_multiple=True):
    """装配体外形（填充凸包）的质心与等效半径；多件/过小/无 → 未知。

    part_mask 取 A 的金属/黄铜掩膜；exclude_mask（手套、料盘区）里的像素先剔除。
    """
    p = _params(params)
    m = np.asarray(part_mask, bool).copy()
    if exclude_mask is not None:
        m &= ~np.asarray(exclude_mask, bool)
    if not m.any():
        return dict(ok=False, reason="没有零件掩膜")
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if n <= 1:
        return dict(ok=False, reason="没有零件掩膜")
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(areas)[::-1]
    big = int(areas[order[0]])
    if big < p["min_part_area_px"]:
        return dict(ok=False, reason="零件外形过小")
    if check_multiple and len(order) > 1 and areas[order[1]] > p["max_second_ratio"] * big:
        return dict(ok=False, reason="画面内有多个相近零件，无法唯一定位顶盖")
    x0, y0, bw, bh, _ = stats[int(order[0]) + 1]
    mg = int(p["border_margin_px"])
    if x0 <= mg or y0 <= mg or x0 + bw >= m.shape[1] - mg or y0 + bh >= m.shape[0] - mg:
        return dict(ok=False, reason="装配体被画面边缘截断，无法可靠定位顶盖")
    comp = (labels == int(order[0]) + 1).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.vstack(cnts))
    hull_mask = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(hull_mask, hull, 1)
    mo = cv2.moments(hull_mask, binaryImage=True)
    if mo["m00"] <= 0:
        return dict(ok=False, reason="零件外形退化")
    area = float(mo["m00"])
    return dict(ok=True, reason="ok", center=(mo["m10"] / area, mo["m01"] / area),
                radius_px=float(np.sqrt(area / np.pi)), hull_mask=hull_mask.astype(bool),
                part_mask=comp.astype(bool))


def locate_cap_ellipse(bgr, center, radius_px, params=None):
    """在彩色图里找顶盖圆盘的椭圆，返回椭圆中心（两焦点中点，倾斜不影响）。

    顶盖是圆盘，倾斜后成像为椭圆；不能用轮圈/外形质心估计（2026-12-03 用户指出并实测偏6~11px）。
    霍夫圆只给近似位置，之后在其环带内取 Canny 边缘点做 cv2.fitEllipse；
    边缘点不足、绕圈覆盖不足、形状不合理 → 返回 None（调用方输出未知，不退回别的估计）。
    """
    p = _params(params)
    h, w = bgr.shape[:2]
    cx, cy = center
    win = p["cap_search_fraction"] * radius_px
    r0 = int(max(20, radius_px * 1.2))
    x0, y0 = int(max(0, cx - r0)), int(max(0, cy - r0))
    x1, y1 = int(min(w, cx + r0)), int(min(h, cy + r0))
    roi = bgr[y0:y1, x0:x1]
    if roi.shape[0] < 20 or roi.shape[1] < 20:
        return None
    g = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 1.5)
    rmin = max(4, int(round(p["cap_r_min_fraction"] * radius_px)))
    rmax = max(rmin + 2, int(round(p["cap_r_max_fraction"] * radius_px)))
    circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=8, param1=60, param2=14,
                               minRadius=rmin, maxRadius=rmax)
    if circles is None:
        return None
    edges = cv2.Canny(g, 30, 90)
    ey, ex = np.nonzero(edges)
    best = None
    for hx, hy, hr in circles[0][:20]:
        hx, hy = float(hx) + x0, float(hy) + y0
        if np.hypot(hx - cx, hy - cy) > win:
            continue
        d = np.hypot(ex + x0 - hx, ey + y0 - hy)
        sel = (d >= 0.7 * hr) & (d <= 1.3 * hr)
        if int(sel.sum()) < p["cap_min_edge_points"]:
            continue
        pts = np.column_stack((ex[sel] + x0, ey[sel] + y0)).astype(np.float32)
        ang = np.arctan2(pts[:, 1] - hy, pts[:, 0] - hx)
        sectors = ((ang + np.pi) / (2 * np.pi) * 8).astype(int) % 8
        covered = int((np.bincount(sectors, minlength=8) >= 3).sum())
        if covered < p["cap_min_sectors"]:
            continue
        (ex0, ey0), (ma, mb), angle = cv2.fitEllipse(pts)
        major, minor = max(ma, mb) / 2.0, min(ma, mb) / 2.0
        if minor <= 0 or minor / major < p["cap_min_axis_ratio"]:
            continue
        if not (0.7 * hr <= major <= 1.4 * hr):
            continue
        if np.hypot(ex0 - hx, ey0 - hy) > p["cap_max_center_shift"] * hr:
            continue
        # 点到椭圆的粗略残差：按各点相对椭圆中心的归一化半径偏差
        t = np.deg2rad(angle)
        dx, dy = pts[:, 0] - ex0, pts[:, 1] - ey0
        u = dx * np.cos(t) + dy * np.sin(t)
        v = -dx * np.sin(t) + dy * np.cos(t)
        a, b = ma / 2.0, mb / 2.0
        resid = float(np.median(np.abs(np.sqrt((u / a) ** 2 + (v / b) ** 2) - 1.0)))
        inside = d < 0.6 * hr
        dens = float(np.count_nonzero(inside)) / max(1.0, np.pi * (0.6 * hr) ** 2)
        score = covered * len(pts) / ((1.0 + 20.0 * resid) * (1.0 + p["cap_interior_edge_weight"] * dens))
        if best is None or score > best["score"]:
            best = dict(center=(float(ex0), float(ey0)), axes=(float(major), float(minor)),
                        angle=float(angle), hough=(hx, hy, float(hr)), edge_points=int(len(pts)),
                        sectors=covered, resid=resid, interior_edge_density=dens, score=float(score))
    return best


def locate_rim_center(high_mask, radius_px, params=None):
    """轮圈圆盘中心：填满轮辐孔洞 → 开运算去掉伸出的把手 → 最大连通域质心。

    顶盖与轮圈同轴；把手长短不一，直接用外形质心会偏几个像素（2026-12-03 实测约6px）。
    """
    p = _params(params)
    m = np.asarray(high_mask, np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 1, thickness=cv2.FILLED)
    k = max(5, int(round(p["handle_open_fraction"] * radius_px)) | 1)
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, stats, cent = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = float(stats[i, cv2.CC_STAT_AREA])
    if area < 0.15 * float(filled.sum()):
        return None
    return dict(center=(float(cent[i][0]), float(cent[i][1])), radius_px=float(np.sqrt(area / np.pi)))


def disc_mask(shape, center, radius):
    vv, uu = np.mgrid[0:shape[0], 0:shape[1]]
    return (uu - center[0]) ** 2 + (vv - center[1]) ** 2 <= radius * radius


def ring_reference_mask(hull_mask, radius_px, params=None, green_mask=None, exclude_mask=None):
    """环绕装配体外形的环形参考区；可限制在绿垫像素内，并排除手/其他物体。"""
    p = _params(params)
    gap = max(int(p["min_gap_px"]), int(round(p["ring_gap_fraction"] * radius_px)))
    width = max(int(p["min_ring_px"]), int(round(p["ring_width_fraction"] * radius_px)))
    hull = np.asarray(hull_mask, np.uint8)

    def grow(r):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.dilate(hull, k).astype(bool)
    ring = grow(gap + width) & ~grow(gap)
    if green_mask is not None:
        ring &= np.asarray(green_mask, bool)
    if exclude_mask is not None:
        ring &= ~np.asarray(exclude_mask, bool)
    return ring


def fit_plane_robust(points, residual_limit_mm=2.0, iterations=5, min_points=50,
                     min_ratio=0.6, max_points=4000):
    """三维点 → 平面 Z=ax+by+c 的法向形式；MAD 迭代剔除离群点。

    返回 dict(ok, normal, offset_mm, rms_mm, inliers, reason)。n·p = offset。
    """
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < max(3, min_points):
        return dict(ok=False, reason="拟合点不足")
    if len(pts) > max_points:
        pts = pts[np.linspace(0, len(pts) - 1, max_points, dtype=int)]
    original, cur = pts, pts
    for _ in range(max(1, iterations)):
        A = np.column_stack((cur[:, :2], np.ones(len(cur))))
        abc, _, rank, _ = np.linalg.lstsq(A, cur[:, 2], rcond=None)
        if rank < 3:
            return dict(ok=False, reason="参考点共线，无法拟合平面")
        n = np.array([-abc[0], -abc[1], 1.0])
        ln = np.linalg.norm(n)
        n /= ln
        off = float(abc[2] / ln)
        res = original @ n - off
        med = np.median(res)
        mad = float(np.median(np.abs(res - med)))
        keep = np.abs(res - med) <= max(residual_limit_mm, 3.0 * mad)
        if int(keep.sum()) < min_points or float(keep.mean()) < min_ratio:
            return dict(ok=False, reason="参考内点不足")
        cur = original[keep]
    A = np.column_stack((cur[:, :2], np.ones(len(cur))))
    abc, _, rank, _ = np.linalg.lstsq(A, cur[:, 2], rcond=None)
    if rank < 3:
        return dict(ok=False, reason="参考退化")
    n = np.array([-abc[0], -abc[1], 1.0])
    ln = np.linalg.norm(n)
    n /= ln
    off = float(abc[2] / ln)
    rms = float(np.sqrt(np.mean((cur @ n - off) ** 2)))
    return dict(ok=True, reason="ok", normal=n, offset_mm=off, rms_mm=rms, inliers=int(len(cur)))


def reject_outliers_mad(values, k=3.0):
    """返回保留掩膜：偏离中位数超过 k×MAD（且至少 0.3mm 底线）的点判离群。"""
    v = np.asarray(values, np.float64)
    med = np.median(v)
    mad = float(np.median(np.abs(v - med)))
    return np.abs(v - med) <= max(k * 1.4826 * mad, 0.3)


def measure_cap_auto(xyz, part_mask, green_mask=None, exclude_mask=None, params=None, bgr=None,
                     cap_override=None):
    """自动定位 → 环形参考平面 → 顶盖测区法向高度（mm）。无效即未知，不补值。

    xyz：(H,W,3) 同帧 SDK 反投影毫米；part_mask：A 的装配体金属/黄铜掩膜。
    """
    p = _params(params)
    out = dict(ok=False, height_mm=None, reason="", surface="cap_region", method="auto_ring")
    xyz = np.asarray(xyz)
    if xyz.ndim != 3 or xyz.shape[2] != 3:
        raise ValueError("xyz 必须是 (H,W,3)")
    shape = xyz.shape[:2]
    for name, m in (("part_mask", part_mask), ("green_mask", green_mask),
                    ("exclude_mask", exclude_mask)):
        if m is not None and np.asarray(m).shape != shape:
            raise ValueError("%s 与 xyz 尺寸不一致" % name)
    loc = locate_part_center(part_mask, p, exclude_mask)
    if not loc["ok"]:
        out["reason"] = loc["reason"]
        return out
    cx, cy = loc["center"]
    r = loc["radius_px"]
    out.update(center_px=[float(cx), float(cy)], part_radius_px=float(r))
    valid = (np.isfinite(xyz).all(axis=2) & (xyz[..., 2] >= p["min_z_mm"])
             & (xyz[..., 2] <= p["max_z_mm"]))
    hub_r = max(p["min_hub_radius_px"], p["hub_fraction"] * r)
    target = disc_mask(shape, (cx, cy), hub_r) & loc["part_mask"]
    if exclude_mask is not None:
        target &= ~np.asarray(exclude_mask, bool)
    ring = ring_reference_mask(loc["hull_mask"], r, p, green_mask, exclude_mask)
    t_all, t_ok = int(target.sum()), int((target & valid).sum())
    out.update(target_points=t_ok, target_valid_ratio=t_ok / max(1, t_all),
               ring_points=int((ring & valid).sum()), target_radius_px=float(hub_r))
    if t_ok < p["min_target_points"] or t_ok / max(1, t_all) < p["min_target_ratio"]:
        out["reason"] = "顶盖测区有效深度不足（反光空洞或被遮挡）"
        return out
    if out["ring_points"] < p["min_ring_points"]:
        out["reason"] = "环形参考面有效深度不足"
        return out
    # 参考必须围住目标：按角度分扇区，足够多的扇区有点才算
    rv, ru = np.nonzero(ring & valid)
    ang = np.arctan2(rv - cy, ru - cx)
    sec = ((ang + np.pi) / (2 * np.pi) * p["sector_count"]).astype(int) % p["sector_count"]
    counts = np.bincount(sec, minlength=p["sector_count"])
    covered = int((counts >= p["min_sector_points"]).sum())
    out["ring_sectors"] = covered
    if covered < p["min_sectors"]:
        out["reason"] = "参考面没有围住顶盖（%d/%d 扇区），可能靠近画面边缘或料盘" % (
            covered, p["sector_count"])
        return out
    fit = fit_plane_robust(xyz[ring & valid], 2.0, p["fit_iterations"],
                           p["min_ring_points"] // 2, 0.5, p["max_fit_points"])
    if not fit["ok"]:
        out["reason"] = "环形参考面：" + fit["reason"]
        return out
    out.update(plane_rms_mm=fit["rms_mm"], reference_inliers=fit["inliers"],
               plane_normal=fit["normal"].tolist(), plane_offset_mm=fit["offset_mm"])
    if fit["rms_mm"] > p["max_plane_rms_mm"]:
        out["reason"] = "环形参考面残差超限"
        return out
    # ★ 二次定位：斜视时底座圆盘会露在轮盘旁边，混进凸包会把质心拽偏、测区落到轮辐上
    #   （2026-12-03 P04 实测偏低2.5mm）。用平面算出每个零件像素的高度，只留「高的」再定位。
    pm = loc["part_mask"] & valid
    hv = fit["offset_mm"] - xyz[pm].astype(np.float64) @ fit["normal"]
    if len(hv) < p["min_target_points"]:
        out["reason"] = "零件有效深度不足，无法二次定位顶盖"
        return out
    high = np.zeros(shape, bool)
    high[pm] = hv >= p["high_fraction"] * float(np.percentile(hv, 90))
    # 第一遍已确认只有一个装配体；二次定位时轮盘可能碎成几块，只取最大块，不再判「多件」
    loc2 = locate_part_center(high, p, check_multiple=False)
    if not loc2["ok"]:
        out["reason"] = "二次定位顶盖失败：" + loc2["reason"]
        return out
    # ★ 搜索种子 = 轮圈圆盘中心（填满孔洞+开运算去把手）。高处外形的质心会被轮盘旁露出的
    #   立柱/底座拉偏约29px，真顶盖掉到搜索窗口外（2026-12-03 左下位置主程序实测假有效64mm）。
    #   种子只划定搜索范围；最终圆心仍来自顶盖椭圆本身。
    rim_seed = locate_rim_center(loc2["part_mask"], loc2["radius_px"], p)
    seed_c = rim_seed["center"] if rim_seed else loc2["center"]
    seed_r = rim_seed["radius_px"] if rim_seed else loc2["radius_px"]
    out.update(seed_px=[float(seed_c[0]), float(seed_c[1])], seed_radius_px=float(seed_r))
    if cap_override is not None:
        # 多帧稳定定位给出的固定椭圆（CapTracker）；本帧只用它取测区，不再自己找圆
        cx2, cy2 = cap_override["center"]
        out.update(cap_ellipse=dict(axes=cap_override["axes"], angle=cap_override.get("angle", 0.0)),
                   locate_method="cap_ellipse_stable")
        hub_r = max(p["min_hub_radius_px"], p["cap_target_fraction"] * cap_override["axes"][1])
    elif bgr is not None:
        # ★ 正式路径：在彩色图里找顶盖椭圆，用椭圆中心（焦点中点）。找不到 = 未知。
        ell = locate_cap_ellipse(bgr, seed_c, seed_r, p)
        if ell is None:
            out["reason"] = "二次定位顶盖失败：彩色图中找不到顶盖椭圆"
            return out
        cx2, cy2 = ell["center"]
        out.update(cap_ellipse=dict(axes=ell["axes"], angle=ell["angle"],
                                    edge_points=ell["edge_points"], sectors=ell["sectors"]),
                   locate_method="cap_ellipse")
        hub_r = max(p["min_hub_radius_px"], p["cap_target_fraction"] * ell["axes"][1])
    else:
        # 仅无彩色图的纯数组测试用：轮圈几何近似，不得用于现场。
        rim = locate_rim_center(loc2["part_mask"], loc2["radius_px"], p)
        if rim is None:
            out["reason"] = "二次定位顶盖失败：找不到轮圈圆盘"
            return out
        cx2, cy2 = rim["center"]
        out["locate_method"] = "rim_geometry_no_image"
        hub_r = max(p["min_hub_radius_px"], p["hub_fraction"] * rim["radius_px"])
    target = disc_mask(shape, (cx2, cy2), hub_r) & loc["part_mask"]
    if exclude_mask is not None:
        target &= ~np.asarray(exclude_mask, bool)
    t_ok2 = int((target & valid).sum())
    out.update(center_hull_px=[float(cx), float(cy)], center_px=[float(cx2), float(cy2)],
               target_radius_px=float(hub_r), target_points=t_ok2,
               target_valid_ratio=t_ok2 / max(1, int(target.sum())))
    if t_ok2 < p["min_target_points"] or out["target_valid_ratio"] < p["min_target_ratio"]:
        out["reason"] = "顶盖测区有效深度不足（二次定位后）"
        return out
    heights = fit["offset_mm"] - xyz[target & valid].astype(np.float64) @ fit["normal"]
    keep = reject_outliers_mad(heights, p["target_mad_k"])
    heights = heights[keep]
    out["target_rejected"] = int((~keep).sum())
    if len(heights) < p["min_target_points"]:
        out["reason"] = "顶盖测区剔除离群后点数不足"
        return out
    out["part_top_p90_mm"] = float(np.percentile(hv, 90))     # 装配体高处（轮盘/顶盖）参考
    out["cap_below_top_mm"] = out["part_top_p90_mm"] - float(np.median(heights))
    spread = float(np.percentile(heights, 90) - np.percentile(heights, 10))
    out["height_spread_mm"] = spread
    if spread > p["max_target_spread_mm"]:
        out["reason"] = "顶盖测区高度散布超限"
        return out
    out.update(ok=True, reason="ok", height_mm=float(np.median(heights)))
    return out


# ── 位置修正：只由「网格重复性实验」拟合，默认不启用 ─────────────────
POSITION_TERMS = ("du", "dv", "r2", "dv2", "du2")


def _pos_features(center_px, image_size, terms=("du", "dv", "r2")):
    w, h = image_size
    du, dv = (center_px[0] - w / 2.0) / w, (center_px[1] - h / 2.0) / h
    table = dict(du=du, dv=dv, r2=du * du + dv * dv, dv2=dv * dv, du2=du * du)
    return np.array([table[t] for t in terms])


def fit_position_correction(records, image_size, min_positions=8, terms=("du", "dv", "r2")):
    """records：[(u,v,measured_mm,truth_mm)]。拟合 误差 ≈ c0 + Σ c_i·term_i。

    terms 取自 POSITION_TERMS（du/dv 为相对画面中心的归一化坐标）。
    c0 是整体偏置；位置项相对训练位置的平均位置扣除，整体平均读数不变。
    样本不足 → 不给修正（ok=False）。★ 候选模型必须用没参与挑选的新位置验证后才能启用。
    """
    terms = tuple(terms)
    if any(t not in POSITION_TERMS for t in terms):
        raise ValueError("未知位置项：%s" % (terms,))
    if len(records) < min_positions:
        return dict(ok=False, reason="位置样本不足（%d<%d）" % (len(records), min_positions))
    X = np.array([[1.0, *_pos_features((u, v), image_size, terms)] for u, v, _, _ in records])
    y = np.array([m - t for _, _, m, t in records], float)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        return dict(ok=False, reason="样本含无效值")
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return dict(ok=False, reason="位置分布退化，无法拟合")
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    feat_mean = X[:, 1:].mean(axis=0)
    return dict(ok=True, reason="ok", coef=[float(c) for c in coef], terms=list(terms),
                feat_mean=[float(v) for v in feat_mean],
                image_size=[int(image_size[0]), int(image_size[1])],
                rms_before_mm=float(np.sqrt(np.mean((y - y.mean()) ** 2))),
                rms_after_mm=float(np.sqrt(np.mean(resid ** 2))))


def apply_position_correction(height_mm, center_px, model):
    """扣除位置相关项；无模型/无效输入 → 原值/None（None 保持未知）。"""
    if height_mm is None or not np.isfinite(height_mm):
        return None
    if not model or not model.get("ok"):
        return float(height_mm)
    f = _pos_features(center_px, model["image_size"], tuple(model.get("terms", ("du", "dv", "r2"))))
    fm = np.asarray(model.get("feat_mean", np.zeros(len(f))), float)
    return float(height_mm - float(np.dot(model["coef"][1:], f - fm)))


class CapTracker:
    """多帧稳定定位 + 逐帧测高取中位数（静止场景下圆心不再每帧乱跳）。

    2026-12-03 实测：单帧定位在静止画面里圆心帧间标准差1~5px、最大偏离13px——
    原因是霍夫搜索种子每帧都变、候选圆来回切换，加上传感器噪声。
    做法：取最近 K 帧，各帧种子取中位数，在 K 帧平均图上定位一次椭圆，得到固定圆心，
    再用同一圆心逐帧测高。种子散得太开（装配体在动）→ 不稳定 → 未知，不出读数。
    """

    def __init__(self, params=None, frames=15, min_frames=8, max_seed_spread_px=4.0):
        self.p = _params(params)
        self.k, self.min_frames, self.max_spread = int(frames), int(min_frames), float(max_seed_spread_px)
        self.items = []

    def reset(self):
        self.items = []

    def add(self, bgr, xyz, part_mask, green_mask=None, exclude_mask=None):
        """加入一帧；返回该帧的单帧结果（仅供取景显示，不是最终读数）。"""
        r = measure_cap_auto(xyz, part_mask, green_mask, exclude_mask, self.p, bgr=bgr)
        self.items.append(dict(bgr=bgr, xyz=xyz, part=part_mask, green=green_mask,
                               excl=exclude_mask, single=r))
        if len(self.items) > self.k:
            self.items.pop(0)
        return r

    def stable(self):
        out = dict(ok=False, height_mm=None, reason="", surface="cap_region", method="auto_ring_stable")
        seeds = [it["single"] for it in self.items if it["single"].get("seed_px")]
        if len(seeds) < self.min_frames:
            out["reason"] = "稳定定位：有效帧不足（%d/%d）" % (len(seeds), self.min_frames)
            return out
        sp = np.array([s["seed_px"] for s in seeds])
        med = np.median(sp, axis=0)
        dist = np.hypot(*(sp - med).T)
        # 用 75 分位判稳定：个别帧种子乱跳（轮盘碎块）只剔除该帧，不否掉整个位置
        spread = float(np.percentile(dist, 75))
        out["seed_spread_px"] = spread
        if spread > self.max_spread:
            out["reason"] = "装配体还在移动或不稳定（种子散布 %.1fpx），请保持静止" % spread
            return out
        keep = dist <= max(2.0 * self.max_spread, 3.0 * spread)
        seeds = [s for s, k in zip(seeds, keep) if k]
        sp = sp[keep]
        med = np.median(sp, axis=0)
        use = [it for it in self.items if it["single"].get("seed_px")]
        use = [it for it, k in zip(use, keep) if k]
        if len(use) < self.min_frames:
            out["reason"] = "稳定定位：剔除离群种子后有效帧不足（%d/%d）" % (len(use), self.min_frames)
            return out
        mean_bgr = np.mean(np.stack([it["bgr"] for it in use]).astype(np.float32), axis=0).astype(np.uint8)
        rad = float(np.median([s["seed_radius_px"] for s in seeds]))
        ell = locate_cap_ellipse(mean_bgr, (float(med[0]), float(med[1])), rad, self.p)
        if ell is None:
            out["reason"] = "二次定位顶盖失败：平均图中找不到顶盖椭圆"
            return out
        override = dict(center=ell["center"], axes=ell["axes"], angle=ell["angle"])
        hs, rs = [], []
        for it in use:
            r = measure_cap_auto(it["xyz"], it["part"], it["green"], it["excl"], self.p,
                                 bgr=it["bgr"], cap_override=override)
            rs.append(r)
            if r["ok"]:
                hs.append(r["height_mm"])
        out.update(center_px=[float(ell["center"][0]), float(ell["center"][1])],
                   cap_ellipse=dict(axes=ell["axes"], angle=ell["angle"]),
                   frames_used=len(use), frames_valid=len(hs))
        if len(hs) < max(3, len(use) // 2):
            reasons = sorted({r["reason"] for r in rs if not r["ok"]})
            out["reason"] = "有效帧不足（%d/%d）：%s" % (len(hs), len(use), "；".join(reasons)[:80])
            return out
        out.update(ok=True, reason="ok", height_mm=float(np.median(hs)),
                   height_std_mm=float(np.std(hs)))
        return out


class PartSettleGate:
    """放置检测：零件在场 + 手已移出 + 位置静止，累计满 hold_s 才放行测高。

    取代 11-05 的固定小框「放进去保持」：不要求对准任何固定位置，
    只看 A 的零件掩膜最大连通域的位置是否静止。移动/手在画面/零件消失都清零。
    """

    def __init__(self, hold_s=2.0, max_move_px=6.0, max_glove_px=20, params=None, motion_p95=7.0):
        self.hold_s, self.max_move, self.max_glove = float(hold_s), float(max_move_px), int(max_glove_px)
        self.motion_p95 = float(motion_p95)   # 静止≈3，平移2px≈10，5px≈20（2026-12-03 实测）
        self.p = _params(params)
        self.reset()

    def reset(self):
        self.ref, self.hold, self.last_t, self.center, self.bad = None, 0.0, None, None, 0
        self.ref_gray, self.ref_box = None, None

    def update(self, part_mask, glove_px, now, gray=None):
        """返回 dict(state, hold_s, center)；state: absent/hand/moving/holding/ready。"""
        dt = 0.0 if self.last_t is None else max(0.0, now - self.last_t)
        self.last_t = now
        if glove_px > self.max_glove:
            self.ref, self.hold, self.ref_gray = None, 0.0, None
            return dict(state="hand", hold_s=0.0, center=None)
        loc = locate_part_center(part_mask, self.p, check_multiple=False)
        if not loc["ok"]:
            self.ref, self.hold, self.ref_gray = None, 0.0, None
            return dict(state="absent", hold_s=0.0, center=None, reason=loc["reason"])
        c = np.array(loc["center"], float)
        self.center = (float(c[0]), float(c[1]))
        if gray is not None:
            # ★ 静止判据用图像差：外形质心会因掩膜边缘闪烁抖 10px 左右，不可靠；
            #   与起始快照在装配体范围内的差（95分位）超过阈值才算移动。
            g = cv2.GaussianBlur(np.asarray(gray, np.uint8), (5, 5), 1.5).astype(np.int16)
            ys, xs = np.nonzero(loc["hull_mask"])
            box = (max(0, int(xs.min()) - 20), max(0, int(ys.min()) - 20),
                   min(g.shape[1], int(xs.max()) + 21), min(g.shape[0], int(ys.max()) + 21))
            if self.ref_gray is None or self.ref_gray.shape != g.shape:
                self.ref_gray, self.ref_box, self.hold = g, box, 0.0
                return dict(state="moving", hold_s=0.0, center=self.center)
            x0, y0, x1, y1 = self.ref_box
            diff = np.abs(g[y0:y1, x0:x1] - self.ref_gray[y0:y1, x0:x1])
            if float(np.percentile(diff, 95)) > self.motion_p95:
                self.ref_gray, self.ref_box, self.hold = g, box, 0.0
                return dict(state="moving", hold_s=0.0, center=self.center)
            self.hold += min(dt, 0.5)
            state = "ready" if self.hold >= self.hold_s else "holding"
            return dict(state=state, hold_s=self.hold, center=self.center)
        if self.ref is None:
            self.ref, self.hold, self.bad = c, 0.0, 0
            return dict(state="moving", hold_s=0.0, center=self.center)
        if float(np.hypot(*(c - self.ref))) > self.max_move:
            # 掩膜外形质心每帧会抖几个像素：单帧超限忽略，连续两帧超限才判「移动」
            self.bad += 1
            if self.bad >= 2:
                self.ref, self.hold, self.bad = c, 0.0, 0
                return dict(state="moving", hold_s=0.0, center=self.center)
            return dict(state="holding" if self.hold > 0 else "moving", hold_s=self.hold,
                        center=self.center)
        self.bad = 0
        self.ref = 0.7 * self.ref + 0.3 * c                      # 平滑参照，避免慢漂累积误判
        self.hold += min(dt, 0.5)
        state = "ready" if self.hold >= self.hold_s else "holding"
        return dict(state=state, hold_s=self.hold, center=self.center)


# ── 精度验收口径（用户 2026-12-03 确定）：阶梯式，满足「任意一档」即通过 ─────────
# 每档 = (误差上限mm, 至少占比)。极端值（最高/最低读数偏很远）不否决：
# 例如即使读数跨 66～69.7mm，只要 ≥50% 的测量误差在 0.1mm 内就直接通过。
# 「0.2～0.3mm 内 60%」取宽的 0.3mm。未知（无效）测量不计入误差统计，单独报告未知率。
ACCURACY_TIERS = ((0.1, 0.50), (0.3, 0.60), (0.5, 0.70), (0.7, 0.80), (1.0, 1.00))


def evaluate_accuracy_tiers(errors_mm, n_unknown=0, tiers=ACCURACY_TIERS):
    """errors_mm：各次有效测量与真值之差（mm，可正可负）。返回各档占比与是否通过。"""
    e = np.abs(np.asarray([x for x in errors_mm if x is not None and np.isfinite(x)], float))
    if len(e) == 0:
        return dict(n=0, n_unknown=int(n_unknown), passed=False, strictest_passed=None,
                    tiers=[], reason="没有有效测量")
    rows = []
    for limit, need in tiers:
        frac = float(np.mean(e <= limit + 1e-9))
        rows.append(dict(limit_mm=limit, need=need, fraction=frac, passed=bool(frac >= need - 1e-9)))
    passed = [r for r in rows if r["passed"]]
    total = len(e) + int(n_unknown)
    return dict(n=int(len(e)), n_unknown=int(n_unknown), unknown_rate=int(n_unknown) / max(1, total),
                passed=bool(passed), tiers=rows,
                strictest_passed=(passed[0]["limit_mm"] if passed else None))
