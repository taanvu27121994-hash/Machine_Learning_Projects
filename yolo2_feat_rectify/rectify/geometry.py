"""R2 rectification: multi-hypothesis quads, edge refinement and VP consistency.

No learned model is used here.  The goal is to replace the single "4-edge or
minAreaRect" decision with several hypotheses scored by image evidence and
tray-mask agreement, then refine the winner to sub-pixel edge positions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

import config as C
from . import metrics
from .baseline import RectifyResult, fit_quad_from_edges, intersect_lines, quad_metrics
from .data import order_quad_landscape, pseudo_gt_quad


@dataclass
class Candidate:
    quad: np.ndarray
    method: str
    score: float = 0.0
    details: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Small geometry helpers
# ---------------------------------------------------------------------------
def _sane_quad(quad: np.ndarray | None, img_w: int, img_h: int, pad_frac: float = 0.55) -> bool:
    if quad is None or not np.isfinite(quad).all():
        return False
    q = np.asarray(quad, dtype=np.float32)
    if not cv2.isContourConvex(np.round(q).astype(np.int32)):
        return False
    edges = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    if min(edges) < 35.0:
        return False
    pad = pad_frac * max(img_w, img_h)
    if np.any(q[:, 0] < -pad) or np.any(q[:, 0] > img_w + pad):
        return False
    if np.any(q[:, 1] < -pad) or np.any(q[:, 1] > img_h + pad):
        return False
    return True


def _quad_from_mask(mask: np.ndarray, method: str) -> tuple[np.ndarray | None, str]:
    ys, xs = np.where(mask > 0)
    if len(xs) < 50:
        return None, "too_few_pixels"
    pts = np.column_stack((xs, ys)).astype(np.float32)
    hull = cv2.convexHull(pts)
    rect = cv2.minAreaRect(hull)
    return order_quad_landscape(cv2.boxPoints(rect).astype(np.float32)), method


def _fit_line(points: np.ndarray) -> np.ndarray | None:
    if len(points) < 6:
        return None
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()


def _fit_line_ransac(points: np.ndarray, thresh: float = 1.8, iters: int = 80) -> np.ndarray | None:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 6:
        return None
    rng = np.random.default_rng(12345)
    best_inliers = None
    best_count = 0
    for _ in range(iters):
        idx = rng.choice(len(pts), size=2, replace=False)
        p0, p1 = pts[idx]
        d = p1 - p0
        n = np.linalg.norm(d)
        if n < 1e-6:
            continue
        normal = np.array([-d[1], d[0]]) / n
        dist = np.abs((pts - p0) @ normal)
        inliers = dist < thresh
        count = int(inliers.sum())
        if count > best_count:
            best_count, best_inliers = count, inliers
    if best_inliers is not None and best_count >= max(8, int(0.25 * len(pts))):
        pts = pts[best_inliers]
    return _fit_line(pts.astype(np.float32).reshape(-1, 1, 2))


def _intersect(l1: np.ndarray | None, l2: np.ndarray | None) -> np.ndarray | None:
    if l1 is None or l2 is None:
        return None
    return intersect_lines(l1.reshape(4, 1), l2.reshape(4, 1))


# ---------------------------------------------------------------------------
# Edge sampling / sub-pixel refinement
# ---------------------------------------------------------------------------
def _gray(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
            + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)


def _edge_point_sets(grad: np.ndarray, quad: np.ndarray, n: int = 55,
                     radius: float = 7.0) -> list[np.ndarray]:
    """For each of the 4 edges, return sub-pixel points snapped to the strongest gradient."""
    q = np.asarray(quad, dtype=np.float32)
    offsets = np.arange(-radius, radius + 0.001, 0.5, dtype=np.float32)
    sets = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        d = p1 - p0
        length = float(np.linalg.norm(d))
        if length < 20:
            sets.append(np.zeros((0, 2), dtype=np.float32))
            continue
        u = d / length
        normal = np.array([-u[1], u[0]], dtype=np.float32)
        ts = np.linspace(0.12, 0.88, n, dtype=np.float32)
        base = p0[None, :] + ts[:, None] * d[None, :]
        # samples[i, j] = gradient at base_i + offsets_j * normal
        xs = base[:, 0][:, None] + offsets[None, :] * normal[0]
        ys = base[:, 1][:, None] + offsets[None, :] * normal[1]
        vals = _bilinear(grad, xs, ys)
        j = vals.argmax(axis=1)
        peak = vals[np.arange(n), j]
        good = peak > 8.0
        # parabolic sub-pixel peak around the integer sample index
        jm = np.clip(j - 1, 0, len(offsets) - 1)
        jp = np.clip(j + 1, 0, len(offsets) - 1)
        ym = vals[np.arange(n), jm]
        y0 = vals[np.arange(n), j]
        yp = vals[np.arange(n), jp]
        denom = (ym - 2 * y0 + yp)
        with np.errstate(invalid="ignore", divide="ignore"):
            delta = np.where(np.abs(denom) > 1e-3, 0.5 * (ym - yp) / denom, 0.0)
        delta = np.clip(delta, -0.5, 0.5)
        sub = offsets[j] + delta * 0.5
        pts = base + sub[:, None] * normal[None, :]
        sets.append(pts[good].astype(np.float32))
    return sets


def refine_quad_subpixel(frame: np.ndarray, quad: np.ndarray, iters: int = 2) -> np.ndarray | None:
    grad = _gray(frame)
    current = np.asarray(quad, dtype=np.float32)
    h, w = frame.shape[:2]
    for _ in range(iters):
        sets = _edge_point_sets(grad, current)
        if min(len(s) for s in sets) < 10:
            return None
        lines = [_fit_line_ransac(s) for s in sets]
        if any(l is None for l in lines):
            return None
        pts = [_intersect(lines[i], lines[(i + 3) % 4]) for i in range(4)]
        if any(p is None for p in pts):
            return None
        new = order_quad_landscape(np.array(pts, dtype=np.float32))
        if not _sane_quad(new, w, h):
            return None
        # Reject a jump that is too large relative to the previous quad
        old_edges = np.array([np.linalg.norm(current[(i + 1) % 4] - current[i]) for i in range(4)])
        new_edges = np.array([np.linalg.norm(new[(i + 1) % 4] - new[i]) for i in range(4)])
        if np.any(np.abs(new_edges - old_edges) > 0.25 * np.maximum(old_edges, 1.0)):
            return None
        current = new
    return current


def refine_with_vanishing_points(frame: np.ndarray, quad: np.ndarray) -> np.ndarray | None:
    """Refit opposite edges so they meet at a shared vanishing point."""
    grad = _gray(frame)
    sets = _edge_point_sets(grad, quad)
    if min(len(s) for s in sets) < 10:
        return None
    lines = [_fit_line_ransac(s) for s in sets]
    if any(l is None for l in lines):
        return None
    vp_tb = _intersect(lines[0], lines[2])  # top, bottom
    vp_lr = _intersect(lines[1], lines[3])  # right, left
    if vp_tb is None or vp_lr is None:
        return None
    h, w = frame.shape[:2]
    # a vanishing point too close to the edge midpoints is numerically unstable
    for vp in (vp_tb, vp_lr):
        if np.linalg.norm(vp - np.asarray(quad).mean(axis=0)) < 0.25 * max(h, w):
            return None

    def line_through(vp: np.ndarray, pts: np.ndarray) -> np.ndarray | None:
        c = pts.mean(axis=0)
        d = c - vp
        n = float(np.linalg.norm(d))
        if n < 1e-3:
            return None
        d = d / n
        return np.array([d[0], d[1], vp[0], vp[1]], dtype=np.float32)

    new_lines = [
        line_through(vp_tb, sets[0]), line_through(vp_lr, sets[1]),
        line_through(vp_tb, sets[2]), line_through(vp_lr, sets[3]),
    ]
    if any(l is None for l in new_lines):
        return None
    pts = [_intersect(new_lines[i], new_lines[(i + 3) % 4]) for i in range(4)]
    if any(p is None for p in pts):
        return None
    new = order_quad_landscape(np.array(pts, dtype=np.float32))
    if not _sane_quad(new, w, h):
        return None
    return new


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def _edge_support(grad: np.ndarray, quad: np.ndarray, n: int = 80) -> float:
    q = np.asarray(quad, dtype=np.float32)
    vals = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        ts = np.linspace(0.05, 0.95, n, dtype=np.float32)
        pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
        vals.append(_bilinear(grad, pts[:, 0], pts[:, 1]))
    v = np.concatenate(vals)
    scale = max(float(np.percentile(grad, 95)), 20.0)
    # fraction of edge samples with a strong gradient (less saturated than the mean)
    return float(np.mean(v > 0.45 * scale))


def _line_quality(grad: np.ndarray, quad: np.ndarray) -> float:
    """How well the four edge point sets agree with a straight line.

    A candidate that snaps to food boundaries often has a strong gradient but a
    poor line fit; this term penalises it.
    """
    sets = _edge_point_sets(grad, quad)
    scores = []
    for pts in sets:
        if len(pts) < 10:
            scores.append(0.0)
            continue
        line = _fit_line_ransac(pts)
        if line is None:
            scores.append(0.0)
            continue
        vx, vy, x0, y0 = [float(v) for v in line.ravel()]
        normal = np.array([-vy, vx], dtype=np.float64)
        dist = np.abs((pts - np.array([x0, y0], dtype=np.float64)) @ normal)
        median = float(np.median(dist))
        inlier_frac = float(np.mean(dist < 1.5))
        scores.append(inlier_frac * float(np.exp(-median / 1.5)))
    return float(np.mean(scores))


def _vp_score(quad: np.ndarray, img_w: int, img_h: int) -> float:
    q = np.asarray(quad, dtype=np.float32)
    lines = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        d = p1 - p0
        n = float(np.linalg.norm(d))
        if n < 1e-3:
            return 0.0
        lines.append(np.array([d[0] / n, d[1] / n, p0[0], p0[1]], dtype=np.float32))
    vp1 = _intersect(lines[0], lines[2])
    vp2 = _intersect(lines[1], lines[3])
    score = 0.0
    for vp in (vp1, vp2):
        if vp is None or not np.isfinite(vp).all():
            score += 0.6  # parallel opposite edges: legitimate for a frontal view
            continue
        inside = -0.1 * img_w <= vp[0] <= 1.1 * img_w and -0.1 * img_h <= vp[1] <= 1.1 * img_h
        score += 0.15 if inside else 1.0
    return score / 2.0


def _geometry_score(quad: np.ndarray, img_w: int, img_h: int) -> float:
    valid, ar, ws, hs = quad_metrics(quad, img_w, img_h)
    # Under perspective the projected AR is not the physical 1.615, so do not
    # reward closeness to 1.615; only penalise wildly implausible values.
    ar_term = 1.0 if 1.15 <= ar <= 2.35 else 0.2
    sym = (ws + hs) / 2.0
    return float(0.45 * ar_term + 0.35 * sym + 0.20 * (1.0 if valid else 0.0))


def score_quad(frame: np.ndarray, grad: np.ndarray, quad: np.ndarray,
               sem_mask: np.ndarray) -> dict:
    h, w = sem_mask.shape[:2]
    extent = ((sem_mask > 0) & (sem_mask != C.CUTLERY_ID)).astype(np.uint8)
    edge = _edge_support(grad, quad)
    line = _line_quality(grad, quad)
    ext_iou = metrics.quad_iou_with_mask(quad, extent)
    warped_extent = metrics.warp_tray(extent, quad)
    fg_cov = float((warped_extent > 0).mean())
    fg_border = metrics.border_score(warped_extent)
    geom = _geometry_score(quad, w, h)
    vp = _vp_score(quad, w, h)
    total = (0.30 * line + 0.15 * edge + 0.20 * ext_iou
             + 0.10 * fg_cov + 0.15 * geom + 0.10 * vp)
    return {
        "edge": round(edge, 4),
        "line": round(line, 4),
        "extent_iou": round(ext_iou, 4),
        "fg_coverage": round(fg_cov, 4),
        "fg_border": round(fg_border, 4),
        "geometry": round(geom, 4),
        "vp": round(vp, 4),
        "total": round(float(total), 4),
    }


# ---------------------------------------------------------------------------
# Candidate generation and final rectification
# ---------------------------------------------------------------------------
def _candidates(frame: np.ndarray, sem_mask: np.ndarray) -> list[Candidate]:
    h, w = sem_mask.shape[:2]
    tray = (sem_mask == C.TRAY_ID).astype(np.uint8)
    extent = ((sem_mask > 0) & (sem_mask != C.CUTLERY_ID)).astype(np.uint8)
    out: list[Candidate] = []

    def add(q, method):
        if q is not None and _sane_quad(q, w, h):
            out.append(Candidate(np.asarray(q, dtype=np.float32), method))

    q_b, m_b = fit_quad_from_edges(tray)
    add(q_b, m_b)
    q_e, m_e = fit_quad_from_edges(extent)
    add(q_e, m_e)

    q_m, _ = _quad_from_mask(tray, "minAreaRect_tray")
    add(q_m, "minAreaRect_tray")
    q_me, _ = _quad_from_mask(extent, "minAreaRect_extent")
    add(q_me, "minAreaRect_extent")

    q_a, m_a = pseudo_gt_quad(tray)
    add(q_a, f"approx_{m_a}")
    q_ae, m_ae = pseudo_gt_quad(extent)
    add(q_ae, f"approx_extent_{m_ae}")

    # Sub-pixel refinements of the strongest structural candidates
    for base, name in ((q_b, "4edge"), (q_m, "minAreaRect"), (q_a, "approx")):
        if base is None:
            continue
        r = refine_quad_subpixel(frame, base)
        add(r, f"subpixel_{name}")
        v = refine_with_vanishing_points(frame, base)
        add(v, f"vp_{name}")

    # Deduplicate almost identical quads (keep the first / most specific name)
    unique: list[Candidate] = []
    for cand in out:
        if any(np.linalg.norm(cand.quad - u.quad) < 3.0 for u in unique):
            continue
        unique.append(cand)
    return unique


def _is_fallback(method: str) -> bool:
    m = method.lower()
    return ("fallback" in m) or ("minarearect" in m)


def r2_quality_ok(det: dict, geom_valid: bool) -> bool:
    """Conservative quality flag for R2 (geometry + confidence + coverage)."""
    return bool(geom_valid and det.get("total", 0.0) >= 0.60 and det.get("fg_coverage", 0.0) >= 0.50)


def fit_quad_r2(frame: np.ndarray, sem_mask: np.ndarray) -> tuple[np.ndarray | None, str, dict, list[Candidate]]:
    h, w = sem_mask.shape[:2]
    grad = _gray(frame)
    candidates = _candidates(frame, sem_mask)
    if not candidates:
        return None, "no_candidate", {}, []

    # The baseline quad is a strong prior.  Only replace it when the R2 score
    # improves by a clear margin; otherwise a noisy predicted mask can drag the
    # selected quad away from the true tray edge.
    tray = (sem_mask == C.TRAY_ID).astype(np.uint8)
    q_base, m_base = fit_quad_from_edges(tray)
    base_score = None
    base_det = None
    if q_base is not None and _sane_quad(q_base, w, h):
        base_det = score_quad(frame, grad, q_base, sem_mask)
        base_score = base_det["total"]

    scored = []
    for cand in candidates:
        det = score_quad(frame, grad, cand.quad, sem_mask)
        valid, _, _, _ = quad_metrics(cand.quad, w, h)
        det["geom_valid"] = bool(valid)
        cand.score = det["total"]
        cand.details = det
        scored.append(cand)
    scored.sort(key=lambda c: c.score, reverse=True)
    valid_scored = [c for c in scored if c.details.get("geom_valid")]
    best = valid_scored[0] if valid_scored else scored[0]

    if q_base is not None and base_score is not None:
        base_valid, _, _, _ = quad_metrics(q_base, w, h)
        margin = 0.0 if _is_fallback(m_base) or not base_valid else 0.02
        if base_valid and (best.score <= base_score + margin):
            best = Candidate(np.asarray(q_base, dtype=np.float32), m_base, base_score, base_det)
            scored.append(best)

    # One more refinement of the winner, but only keep it if the score improves
    r = refine_quad_subpixel(frame, best.quad, iters=2)
    if r is not None:
        det = score_quad(frame, grad, r, sem_mask)
        if det["total"] > best.score + 0.005:
            best = Candidate(r, f"refined_{best.method}", det["total"], det)
            scored.append(best)
    return best.quad, f"best_{best.method}", best.details, scored


def rectify_tray_r2(img: np.ndarray, sem_mask: np.ndarray, out_w: int = C.OUT_W,
                    out_h: int = C.OUT_H) -> RectifyResult:
    quad, method, det, scored = fit_quad_r2(img, sem_mask)
    if quad is None:
        return RectifyResult(
            warped_img=cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_LINEAR),
            warped_mask=cv2.resize(sem_mask, (out_w, out_h), interpolation=cv2.INTER_NEAREST),
            homography=None,
            quad_xy=None,
            tray_aspect_ratio=0.0,
            method=method,
            quality_ok=False,
            warning="未找到可用餐盘四边形，已跳过透视变换。",
            details={"candidates": [(c.method, c.score) for c in scored]},
        )

    valid, ar, ws, hs = quad_metrics(quad, sem_mask.shape[1], sem_mask.shape[0])
    quality_ok = r2_quality_ok(det, valid)
    warning = None
    if not quality_ok:
        warning = (f"R2 置信度不足 (AR={ar:.2f}, extent_iou={det.get('extent_iou')}, "
                   f"fg_cov={det.get('fg_coverage')}, edge={det.get('edge')})")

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
        w_sym=round(ws, 4),
        h_sym=round(hs, 4),
        details={"score": det, "candidates": [(c.method, round(c.score, 4)) for c in scored]},
    )
