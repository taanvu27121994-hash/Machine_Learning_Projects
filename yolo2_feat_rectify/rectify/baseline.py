"""Faithful copy of the existing yolo2 tray-rectification algorithm.

Source: D:\\我的文件\\机器学习PJ\\yolo2\\pipeline\\homography_nutrition.py
Only the canonical output height is parameterised so R1 can use the exact
42:26 ratio (480x297) instead of the legacy 480x300.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

import config as C
from .data import order_quad_landscape


@dataclass
class RectifyResult:
    warped_img: np.ndarray
    warped_mask: np.ndarray
    homography: np.ndarray | None
    quad_xy: np.ndarray | None
    tray_aspect_ratio: float
    method: str
    quality_ok: bool
    warning: str | None = None
    w_sym: float = 0.0
    h_sym: float = 0.0
    details: dict = field(default_factory=dict)


def quad_metrics(quad: np.ndarray, img_w: int, img_h: int) -> tuple[bool, float, float, float]:
    w_top = float(np.linalg.norm(quad[1] - quad[0]))
    w_bot = float(np.linalg.norm(quad[2] - quad[3]))
    h_left = float(np.linalg.norm(quad[3] - quad[0]))
    h_right = float(np.linalg.norm(quad[2] - quad[1]))
    min_edge = min(w_top, w_bot, h_left, h_right)
    ar = (0.5 * (w_top + w_bot)) / max(0.5 * (h_left + h_right), 1.0)
    w_sym = min(w_top, w_bot) / max(w_top, w_bot, 1e-3)
    h_sym = min(h_left, h_right) / max(h_left, h_right, 1e-3)
    is_convex = bool(cv2.isContourConvex(np.round(quad).astype(np.int32)))

    pad = 0.35 * max(img_w, img_h)
    in_bounds = bool(
        np.all(quad[:, 0] >= -pad)
        and np.all(quad[:, 0] <= img_w + pad)
        and np.all(quad[:, 1] >= -pad)
        and np.all(quad[:, 1] <= img_h + pad)
    )
    valid = (
        is_convex
        and in_bounds
        and min_edge > 40.0
        and (1.32 <= ar <= 1.92)
        and w_sym >= 0.72
        and h_sym >= 0.72
    )
    return valid, ar, w_sym, h_sym


def intersect_lines(l1: np.ndarray, l2: np.ndarray) -> np.ndarray | None:
    vx1, vy1, x1, y1 = [float(v) for v in l1.ravel()]
    vx2, vy2, x2, y2 = [float(v) for v in l2.ravel()]
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-6:
        return None
    rhs_x = x2 - x1
    rhs_y = y2 - y1
    t = (rhs_x * (-vy2) - rhs_y * (-vx2)) / det
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)


def fit_quad_from_edges(tray_mask: np.ndarray) -> tuple[np.ndarray | None, str]:
    h, w = tray_mask.shape
    bin_m = (tray_mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    if n <= 1:
        return None, "no_tray_pixels"
    largest = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    max_area = int(stats[largest, cv2.CC_STAT_AREA])
    if max_area < 0.04 * h * w:
        return None, "tray_too_small"

    lx, ly, lw, lh = [int(v) for v in stats[largest, :4]]
    pad_x, pad_y = int(0.12 * w), int(0.12 * h)
    comp = np.zeros((h, w), dtype=np.uint8)
    min_piece_area = max(400, int(0.05 * max_area))
    for cid in range(1, n):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if cid != largest and area < min_piece_area:
            continue
        cx, cy, cw, ch = [int(v) for v in stats[cid, :4]]
        near_main = not (
            cx > lx + lw + pad_x or cx + cw < lx - pad_x or cy > ly + lh + pad_y or cy + ch < ly - pad_y
        )
        if near_main:
            comp[labels == cid] = 255

    comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, "no_contours"
    all_cnt_pts = np.vstack(contours)

    hull = cv2.convexHull(all_cnt_pts)
    hull_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(hull_mask, [hull], -1, 255, thickness=-1)
    hull_contours, _ = cv2.findContours(hull_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not hull_contours:
        return None, "no_contours"
    pts = max(hull_contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)

    rect = cv2.minAreaRect(hull.astype(np.float32))
    box = order_quad_landscape(cv2.boxPoints(rect).astype(np.float32))

    center = box.mean(axis=0)
    u_vec = box[1] - box[0]
    v_vec = box[3] - box[0]
    u_len = max(float(np.linalg.norm(u_vec)), 1.0)
    v_len = max(float(np.linalg.norm(v_vec)), 1.0)
    u_hat = u_vec / u_len
    v_hat = v_vec / v_len

    rel = pts - center
    u_coord = (rel @ u_hat) / u_len
    v_coord = (rel @ v_hat) / v_len

    margin = 0.5
    not_border = (pts[:, 0] > margin) & (pts[:, 0] < w - 1 - margin) & (pts[:, 1] > margin) & (pts[:, 1] < h - 1 - margin)

    top_pts = pts[not_border & (v_coord < -0.38) & (np.abs(u_coord) > 0.10) & (np.abs(u_coord) < 0.42)]
    bot_pts = pts[not_border & (v_coord > 0.38) & (np.abs(u_coord) > 0.10) & (np.abs(u_coord) < 0.42)]
    left_pts = pts[not_border & (u_coord < -0.38) & (np.abs(v_coord) < 0.38)]
    right_pts = pts[not_border & (u_coord > 0.38) & (np.abs(v_coord) < 0.38)]

    if min(len(top_pts), len(bot_pts), len(left_pts), len(right_pts)) < 12:
        return box, "minAreaRect_hull_fallback"

    l_top = cv2.fitLine(top_pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
    l_bot = cv2.fitLine(bot_pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
    l_left = cv2.fitLine(left_pts, cv2.DIST_HUBER, 0, 0.01, 0.01)
    l_right = cv2.fitLine(right_pts, cv2.DIST_HUBER, 0, 0.01, 0.01)

    tl = intersect_lines(l_top, l_left)
    tr = intersect_lines(l_top, l_right)
    br = intersect_lines(l_bot, l_right)
    bl = intersect_lines(l_bot, l_left)
    if any(p is None for p in (tl, tr, br, bl)):
        return box, "minAreaRect_hull_fallback"

    quad = order_quad_landscape(np.array([tl, tr, br, bl], dtype=np.float32))
    valid, _, _, _ = quad_metrics(quad, w, h)
    if not valid:
        return box, "minAreaRect_hull_fallback"
    return quad, "4edge_hull_huber"


def rectify_tray(img: np.ndarray, sem_mask: np.ndarray, tray_class_id: int = C.TRAY_ID,
                 out_w: int = C.OUT_W, out_h: int = C.OUT_H) -> RectifyResult:
    h, w = sem_mask.shape[:2]
    tray_region = (sem_mask == tray_class_id)
    if int(tray_region.sum()) < 500:
        tray_region = (sem_mask > 0) & (sem_mask != C.CUTLERY_ID)

    quad, method = fit_quad_from_edges(tray_region.astype(np.uint8))
    if quad is not None:
        valid, ar, _, _ = quad_metrics(quad, w, h)
        if not valid:
            food_tray = ((sem_mask > 0) & (sem_mask != C.CUTLERY_ID)).astype(np.uint8)
            quad_ft, method_ft = fit_quad_from_edges(food_tray)
            if quad_ft is not None:
                valid_ft, ar_ft, _, _ = quad_metrics(quad_ft, w, h)
                if valid_ft or abs(ar_ft - C.TRAY_AR) < abs(ar - C.TRAY_AR):
                    quad = quad_ft
                    method = f"{method_ft}_plus_food"

    if quad is None:
        return RectifyResult(
            warped_img=cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_LINEAR),
            warped_mask=cv2.resize(sem_mask, (out_w, out_h), interpolation=cv2.INTER_NEAREST),
            homography=None,
            quad_xy=None,
            tray_aspect_ratio=0.0,
            method=method,
            quality_ok=False,
            warning="未检测到完整餐盘，已跳过透视变换（仅做尺寸缩放）。",
        )

    quality_ok, ar, w_sym, h_sym = quad_metrics(quad, w, h)
    warning = None
    if not quality_ok:
        warning = f"餐盘四角点几何异常 (AR={ar:.2f}, w_sym={w_sym:.2f}, h_sym={h_sym:.2f})，可能存在边缘裁切或重度遮挡。"

    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(quad, dst)
    warped_img = cv2.warpPerspective(img, H, (out_w, out_h), flags=cv2.INTER_LINEAR)
    warped_mask = cv2.warpPerspective(sem_mask, H, (out_w, out_h), flags=cv2.INTER_NEAREST)

    return RectifyResult(
        warped_img=warped_img,
        warped_mask=warped_mask,
        homography=H,
        quad_xy=quad,
        tray_aspect_ratio=round(ar, 4),
        method=method,
        quality_ok=quality_ok,
        warning=warning,
        w_sym=round(w_sym, 4),
        h_sym=round(h_sym, 4),
    )
