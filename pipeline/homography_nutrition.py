"""Robust tray-driven Homography rectification, det+sem fusion, and nutrition estimation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


DB_PATH = Path(__file__).resolve().parent / "nutrition_db.json"

# Mutually exclusive visual-confusion groups where two boxes overlapping heavily represent competing guesses
CONFUSION_GROUPS = (
    {"milk", "vanillayogurt", "soup", "custard"},
    {"orangejuice", "applejuice", "jelly"},
    {"tartaresauce", "margarine"},
)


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


def load_nutrition_db(path: Path = DB_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _order_quad_landscape(pts: np.ndarray) -> np.ndarray:
    """Order 4 convex corner points as (TL, TR, BR, BL) with long edges horizontal, without vertex collisions."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]  # strict clockwise order in image coordinates (y-down)

    e01 = float(np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[3] - pts[2]))
    e12 = float(np.linalg.norm(pts[2] - pts[1]) + np.linalg.norm(pts[0] - pts[3]))
    if e12 > e01:
        pts = np.roll(pts, -1, axis=0)

    # Disambiguate 180-degree flip: pick the long edge with smaller average y as top (TL -> TR)
    top_y_a = 0.5 * (pts[0, 1] + pts[1, 1])
    top_y_b = 0.5 * (pts[2, 1] + pts[3, 1])
    if top_y_b < top_y_a or (abs(top_y_b - top_y_a) < 1e-3 and pts[2, 0] < pts[0, 0]):
        pts = np.roll(pts, 2, axis=0)
    return pts.astype(np.float32)


def _quad_metrics(quad: np.ndarray, img_w: int, img_h: int) -> tuple[bool, float, float, float]:
    """Return (valid, aspect_ratio, w_symmetry, h_symmetry) for a landscape-ordered quad."""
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


def _intersect_lines(l1: np.ndarray, l2: np.ndarray) -> np.ndarray | None:
    """Intersect two cv2.fitLine outputs (vx, vy, x0, y0)."""
    vx1, vy1, x1, y1 = [float(v) for v in l1.ravel()]
    vx2, vy2, x2, y2 = [float(v) for v in l2.ravel()]
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-6:
        return None
    rhs_x = x2 - x1
    rhs_y = y2 - y1
    t = (rhs_x * (-vy2) - rhs_y * (-vx2)) / det
    return np.array([x1 + t * vx1, y1 + t * vy1], dtype=np.float32)


def _fit_tray_quad_from_edges(tray_mask: np.ndarray) -> tuple[np.ndarray | None, str]:
    """Fit 4 rigid straight edges to the tray convex hull (bridging food indentations, ignoring cutlery protrusions)."""
    h, w = tray_mask.shape
    bin_m = (tray_mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    if n <= 1:
        return None, "no_tray_pixels"
    largest = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    max_area = int(stats[largest, cv2.CC_STAT_AREA])
    if max_area < 0.04 * h * w:
        return None, "tray_too_small"

    # Keep the largest component plus any large tray island split by tall bottles/cutlery near the main tray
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

    # Convex hull over merged tray islands bridges notches & gaps from cups/cutlery
    hull = cv2.convexHull(all_cnt_pts)
    hull_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(hull_mask, [hull], -1, 255, thickness=-1)
    hull_contours, _ = cv2.findContours(hull_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not hull_contours:
        return None, "no_contours"
    pts = max(hull_contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)

    rect = cv2.minAreaRect(hull.astype(np.float32))
    box = _order_quad_landscape(cv2.boxPoints(rect).astype(np.float32))

    # Local basis vectors from ordered minAreaRect
    center = box.mean(axis=0)
    u_vec = box[1] - box[0]
    v_vec = box[3] - box[0]
    u_len = max(float(np.linalg.norm(u_vec)), 1.0)
    v_len = max(float(np.linalg.norm(v_vec)), 1.0)
    u_hat = u_vec / u_len
    v_hat = v_vec / v_len

    rel = pts - center
    u_coord = (rel @ u_hat) / u_len  # approx [-0.5, 0.5]
    v_coord = (rel @ v_hat) / v_len  # approx [-0.5, 0.5]

    margin = 0.5
    not_border = (pts[:, 0] > margin) & (pts[:, 0] < w - 1 - margin) & (pts[:, 1] > margin) & (pts[:, 1] < h - 1 - margin)

    # Sample straight middle rim segments on the convex hull, excluding corners and hinge notch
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

    tl = _intersect_lines(l_top, l_left)
    tr = _intersect_lines(l_top, l_right)
    br = _intersect_lines(l_bot, l_right)
    bl = _intersect_lines(l_bot, l_left)
    if any(p is None for p in (tl, tr, br, bl)):
        return box, "minAreaRect_hull_fallback"

    quad = _order_quad_landscape(np.array([tl, tr, br, bl], dtype=np.float32))
    valid, _, _, _ = _quad_metrics(quad, w, h)
    if not valid:
        return box, "minAreaRect_hull_fallback"
    return quad, "4edge_hull_huber"


def rectify_tray(
    img: np.ndarray,
    sem_mask: np.ndarray,
    tray_class_id: int = 32,
    out_w: int = 480,
    out_h: int = 300,
) -> RectifyResult:
    """Warp image & semantic mask to canonical upright tray coordinates via Homography."""
    h, w = sem_mask.shape[:2]
    tray_region = (sem_mask == tray_class_id)
    if int(tray_region.sum()) < 500:
        tray_region = (sem_mask > 0) & (sem_mask != 33)

    quad, method = _fit_tray_quad_from_edges(tray_region.astype(np.uint8))
    if quad is not None:
        valid, ar, _, _ = _quad_metrics(quad, w, h)
        if not valid:
            # If foods occluded an entire rim/corner of the tray mask, merge non-cutlery foods + tray
            food_tray = ((sem_mask > 0) & (sem_mask != 33)).astype(np.uint8)
            quad_ft, method_ft = _fit_tray_quad_from_edges(food_tray)
            if quad_ft is not None:
                valid_ft, ar_ft, _, _ = _quad_metrics(quad_ft, w, h)
                if valid_ft or abs(ar_ft - 1.615) < abs(ar - 1.615):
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

    quality_ok, ar, w_sym, h_sym = _quad_metrics(quad, w, h)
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
    )


def fuse_det_and_sem(
    sem_probs: np.ndarray,
    det_boxes: list[dict],
    classes_34: list[dict],
    prob_threshold: float = 0.42,
    min_region_px: int = 15,
) -> tuple[np.ndarray, list[dict]]:
    """Fuse detection boxes and semantic probability map (C, H, W) to suppress false positives & confusion pairs.

    1) Threshold pixels where max(prob) < prob_threshold -> background (0).
    2) Suppress isolated food regions (< min_region_px) or food classes with no detection box AND low mean prob (< 0.72),
       eliminating stray patches like the false Sandwich edge on 4003a.jpg.
    3) Resolve mutually exclusive container conflicts (e.g. milk vs vanillayogurt) in det_boxes using semantic pixel vote.
    """
    c, h, w = sem_probs.shape
    max_p = sem_probs.max(axis=0)
    mask = sem_probs.argmax(axis=0).astype(np.uint8)
    mask[max_p < prob_threshold] = 0

    det_by_cls: dict[str, list[dict]] = {}
    for d in det_boxes:
        det_by_cls.setdefault(d["class_name"], []).append(d)

    name_to_sem_id = {c["name"]: c["id"] for c in classes_34 if 1 <= c["id"] <= 31}

    # Step 1 (Det -> Sem): When a high-confidence detection box covers semantic food pixels
    # whose semantic class has ZERO detection support (e.g., sidesalad mislabeled as cannedfruit),
    # let the detection class guide those pixels if no competing det box covers them.
    for d in sorted(det_boxes, key=lambda x: -x["confidence"]):
        if d["confidence"] < 0.55:
            continue
        det_sem_id = name_to_sem_id.get(d["class_name"])
        if det_sem_id is None:
            continue
        bx1, by1, bx2, by2 = [int(round(v)) for v in d["box_xyxy"]]
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(w, bx2), min(h, by2)
        if bx2 <= bx1 or by2 <= by1:
            continue
        roi_mask = mask[by1:by2, bx1:bx2]
        roi_food = (roi_mask >= 1) & (roi_mask <= 31)
        if not np.any(roi_food):
            continue
        # Only override food pixels whose semantic class is NOT supported by any detection box
        unsupported_px = np.zeros_like(roi_food)
        for sem_cid in np.unique(roi_mask[roi_food]):
            sem_cid = int(sem_cid)
            if sem_cid == det_sem_id:
                continue
            sem_cname = classes_34[sem_cid]["name"]
            if sem_cname not in det_by_cls:
                unsupported_px |= (roi_mask == sem_cid)
        if np.any(unsupported_px):
            # Require at least minimal semantic plausibility OR strong detector dominance (conf >= 0.70)
            det_prob_in_roi = float(sem_probs[det_sem_id, by1:by2, bx1:bx2][unsupported_px].mean())
            if d["confidence"] >= 0.70 or det_prob_in_roi >= 0.05:
                roi_mask[unsupported_px] = det_sem_id

    # Step 2 (Sem -> Sem cleanup): Check semantic regions for food classes 1..31
    for cid in range(1, min(32, c)):
        cname = classes_34[cid]["name"]
        bin_m = (mask == cid).astype(np.uint8)
        if not np.any(bin_m):
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
        has_det = cname in det_by_cls and any(d["confidence"] >= 0.25 for d in det_by_cls[cname])

        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            comp = labels == i
            if area < min_region_px:
                mask[comp] = 0
                continue
            mean_prob = float(sem_probs[cid][comp].mean())
            x, y, bw, bh = [int(v) for v in stats[i, :4]]
            box_supported = False
            for d in det_by_cls.get(cname, []):
                bx1, by1, bx2, by2 = d["box_xyxy"]
                ix1, iy1 = max(x, bx1), max(y, by1)
                ix2, iy2 = min(x + bw, bx2), min(y + bh, by2)
                if ix2 > ix1 and iy2 > iy1:
                    box_supported = True
                    break
            if not box_supported and (not has_det) and (mean_prob < 0.75 or area < 120):
                mask[comp] = 0

    # Step 3 (Sem -> Det filtering): Resolve mutually exclusive overlaps & low-conf boxes contradicted by semantic map
    filtered_dets = list(det_boxes)
    to_drop = set()
    for idx, d in enumerate(filtered_dets):
        if d["confidence"] >= 0.55:
            continue
        det_sem_id = name_to_sem_id.get(d["class_name"])
        if det_sem_id is None:
            continue
        bx1, by1, bx2, by2 = [int(round(v)) for v in d["box_xyxy"]]
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(w, bx2), min(h, by2)
        roi = mask[by1:by2, bx1:bx2]
        if roi.size > 0:
            own_frac = float(np.mean(roi == det_sem_id))
            other_food_frac = float(np.mean((roi >= 1) & (roi <= 31) & (roi != det_sem_id)))
            if own_frac < 0.02 and other_food_frac >= 0.25:
                to_drop.add(idx)

    for i in range(len(filtered_dets)):
        if i in to_drop:
            continue
        for j in range(i + 1, len(filtered_dets)):
            if j in to_drop:
                continue
            d1, d2 = filtered_dets[i], filtered_dets[j]
            same_group = any({d1["class_name"], d2["class_name"]} <= grp for grp in CONFUSION_GROUPS)
            if not same_group:
                continue
            b1, b2 = d1["box_xyxy"], d2["box_xyxy"]
            ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
            ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0:
                continue
            ua = (b1[2] - b1[0]) * (b1[3] - b1[1]) + (b2[2] - b2[0]) * (b2[3] - b2[1]) - inter
            if inter / max(ua, 1e-6) >= 0.55:
                # Vote using semantic mask inside intersection
                rx1, ry1 = max(0, int(ix1)), max(0, int(iy1))
                rx2, ry2 = min(w, int(ix2)), min(h, int(iy2))
                roi = mask[ry1:ry2, rx1:rx2]
                id1 = next((x["id"] for x in classes_34 if x["name"] == d1["class_name"]), -1)
                id2 = next((x["id"] for x in classes_34 if x["name"] == d2["class_name"]), -1)
                s1 = d1["confidence"] + 0.3 * (float(np.mean(roi == id1)) if roi.size and id1 > 0 else 0.0)
                s2 = d2["confidence"] + 0.3 * (float(np.mean(roi == id2)) if roi.size and id2 > 0 else 0.0)
                to_drop.add(j if s1 >= s2 else i)

    kept_dets = [d for idx, d in enumerate(filtered_dets) if idx not in to_drop]
    return mask, kept_dets


def estimate_nutrition(
    warped_mask: np.ndarray,
    classes_34: list[dict],
    db: dict[str, Any] | None = None,
    tray_width_cm: float | None = None,
    tray_height_cm: float | None = None,
) -> dict[str, Any]:
    """Compute standardized physical area (cm^2), estimated weight (g), and nutrition from a rectified mask."""
    if db is None:
        db = load_nutrition_db()
    ref = db["tray_reference"]
    w_cm = tray_width_cm or ref["width_cm"]
    h_cm = tray_height_cm or ref["height_cm"]
    tray_area_cm2 = w_cm * h_cm
    total_px = float(warped_mask.size)
    cm2_per_px = tray_area_cm2 / total_px

    foods_db = db["foods"]
    id_to_entry = {c["id"]: c for c in classes_34}

    ids, counts = np.unique(warped_mask, return_counts=True)
    items = []
    totals = {"area_cm2": 0.0, "weight_g": 0.0, "kcal": 0.0, "protein_g": 0.0, "fat_g": 0.0, "carbs_g": 0.0}

    for cid, px in zip(ids, counts):
        cid, px = int(cid), int(px)
        if cid <= 0 or cid >= 32 or px < 10:
            continue
        cname = id_to_entry[cid]["name"]
        info = foods_db.get(cname)
        if info is None:
            continue

        area_cm2 = px * cm2_per_px
        tray_pct = 100.0 * px / total_px
        std_area = max(float(info["std_area_cm2"]), 1.0)
        std_g = float(info["std_serving_g"])
        geom = info["geometry"]

        # Weight estimation:
        # - flat/mound: linear in rectified area (clamped mildly only against extreme outliers)
        # - container: rectified projected area tracks visible portion ratio (clamped to [0, 1.15] of standard serving)
        ratio = area_cm2 / std_area
        if geom == "container":
            serving_ratio = min(ratio, 1.15)
            est_g = std_g * serving_ratio
            method_note = "容器折算(标准份×面积比)"
        else:
            est_g = std_g * ratio
            method_note = "平面面积密度换算"

        nut = info["per_100g"]
        scale_100 = est_g / 100.0
        kcal = nut["kcal"] * scale_100
        prot = nut["protein_g"] * scale_100
        fat = nut["fat_g"] * scale_100
        carbs = nut["carbs_g"] * scale_100

        row = {
            "class_id": cid,
            "class_name": cname,
            "label_zh": info["label_zh"],
            "geometry": geom,
            "method": method_note,
            "rectified_pixels": px,
            "tray_area_pct": round(tray_pct, 2),
            "area_cm2": round(area_cm2, 2),
            "estimated_weight_g": round(est_g, 1),
            "kcal": round(kcal, 1),
            "protein_g": round(prot, 1),
            "fat_g": round(fat, 1),
            "carbs_g": round(carbs, 1),
        }
        items.append(row)
        totals["area_cm2"] += area_cm2
        totals["weight_g"] += est_g
        totals["kcal"] += kcal
        totals["protein_g"] += prot
        totals["fat_g"] += fat
        totals["carbs_g"] += carbs

    items.sort(key=lambda r: r["kcal"], reverse=True)
    return {
        "tray_calibration_cm": {"width_cm": w_cm, "height_cm": h_cm, "area_cm2": round(tray_area_cm2, 1)},
        "items": items,
        "totals": {k: round(v, 1) for k, v in totals.items()},
    }


def compare_before_after(
    before_mask: np.ndarray,
    after_mask: np.ndarray,
    classes_34: list[dict],
    db: dict[str, Any] | None = None,
    tray_width_cm: float | None = None,
    tray_height_cm: float | None = None,
) -> dict[str, Any]:
    """Compare rectified before-meal and after-meal masks to compute net consumed food & nutrients."""
    before_nut = estimate_nutrition(before_mask, classes_34, db, tray_width_cm, tray_height_cm)
    after_nut = estimate_nutrition(after_mask, classes_34, db, tray_width_cm, tray_height_cm)

    after_map = {r["class_name"]: r for r in after_nut["items"]}
    consumed_items = []
    totals = {"consumed_weight_g": 0.0, "consumed_kcal": 0.0, "protein_g": 0.0, "fat_g": 0.0, "carbs_g": 0.0}

    for b in before_nut["items"]:
        cname = b["class_name"]
        a = after_map.get(cname)
        rem_area = a["area_cm2"] if a else 0.0
        rem_g = min(b["estimated_weight_g"], a["estimated_weight_g"]) if a else 0.0
        consumed_g = max(0.0, b["estimated_weight_g"] - rem_g)
        intake_pct = 100.0 * consumed_g / max(b["estimated_weight_g"], 1e-6)
        factor = consumed_g / max(b["estimated_weight_g"], 1e-6)
        c_kcal = b["kcal"] * factor
        c_prot = b["protein_g"] * factor
        c_fat = b["fat_g"] * factor
        c_carb = b["carbs_g"] * factor

        consumed_items.append({
            "class_name": cname,
            "label_zh": b["label_zh"],
            "before_area_cm2": b["area_cm2"],
            "after_area_cm2": round(rem_area, 2),
            "before_weight_g": b["estimated_weight_g"],
            "remaining_weight_g": round(rem_g, 1),
            "consumed_weight_g": round(consumed_g, 1),
            "intake_pct": round(intake_pct, 1),
            "consumed_kcal": round(c_kcal, 1),
        })
        totals["consumed_weight_g"] += consumed_g
        totals["consumed_kcal"] += c_kcal
        totals["protein_g"] += c_prot
        totals["fat_g"] += c_fat
        totals["carbs_g"] += c_carb

    return {
        "before_totals": before_nut["totals"],
        "after_totals": after_nut["totals"],
        "consumed_totals": {k: round(v, 1) for k, v in totals.items()},
        "overall_intake_pct": round(
            100.0 * totals["consumed_kcal"] / max(before_nut["totals"]["kcal"], 1e-6), 1
        ),
        "items": consumed_items,
    }
