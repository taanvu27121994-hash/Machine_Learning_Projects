"""Metrics used to judge view rectification, independent of the fitting method."""
from __future__ import annotations

import numpy as np
import cv2

import config as C


def quad_diag(quad: np.ndarray) -> float:
    q = np.asarray(quad, dtype=np.float32)
    return 0.5 * (float(np.linalg.norm(q[2] - q[0])) + float(np.linalg.norm(q[3] - q[1])))


def corner_error(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Return (mean_l2_px, normalized_by_gt_diagonal).

    Corner order can be cyclically shifted between two otherwise identical
    quads (e.g. one starts at TL and the other at TR), so try all four shifts
    and keep the best match.
    """
    p = np.asarray(pred, dtype=np.float32).reshape(4, 2)
    g = np.asarray(gt, dtype=np.float32).reshape(4, 2)
    best = None
    for k in range(4):
        d = np.linalg.norm(np.roll(p, k, axis=0) - g, axis=1).mean()
        if best is None or d < best:
            best = float(d)
    diag = max(quad_diag(g), 1.0)
    return best, best / diag


def edge_lengths(quad: np.ndarray) -> tuple[float, float, float, float]:
    q = np.asarray(quad, dtype=np.float32)
    return tuple(float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4))  # type: ignore


def projected_ar(quad: np.ndarray) -> float:
    w_top, h_right, w_bot, h_left = edge_lengths(quad)
    return (0.5 * (w_top + w_bot)) / max(0.5 * (h_left + h_right), 1.0)


def symmetry(quad: np.ndarray) -> tuple[float, float]:
    w_top, h_right, w_bot, h_left = edge_lengths(quad)
    return (min(w_top, w_bot) / max(w_top, w_bot, 1e-3),
            min(h_left, h_right) / max(h_left, h_right, 1e-3))


def polygon_mask(quad: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(np.asarray(quad, dtype=np.float32)).astype(np.int32)], 1)
    return mask.astype(bool)


def quad_iou_with_mask(quad: np.ndarray, mask: np.ndarray) -> float:
    """IoU between the fitted quad and the tray mask (penalises too small and too large)."""
    qm = polygon_mask(quad, mask.shape)
    mm = mask.astype(bool)
    inter = np.logical_and(qm, mm).sum()
    union = np.logical_or(qm, mm).sum()
    return float(inter / union) if union else 0.0


def warp_tray(tray_mask: np.ndarray, quad: np.ndarray, out_w: int = C.OUT_W,
              out_h: int = C.OUT_H) -> np.ndarray:
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(np.asarray(quad, dtype=np.float32), dst)
    return cv2.warpPerspective(tray_mask, H, (out_w, out_h), flags=cv2.INTER_NEAREST)


def coverage(warped_tray: np.ndarray) -> float:
    return float((warped_tray == C.TRAY_ID).mean())


def foreground_coverage(warped_mask: np.ndarray) -> float:
    """Fraction of the rectified output covered by tray/food/cutlery (not background)."""
    return float((warped_mask > 0).mean())


def border_score(warped_tray: np.ndarray, band_frac: float = 0.04) -> float:
    """Foreground fraction in a thin band along all four output borders (1 = fills them)."""
    t = warped_tray > 0
    if not t.size:
        return 0.0
    h, w = t.shape[:2]
    b = max(1, int(round(min(h, w) * band_frac)))
    parts = [t[:b, :].mean(), t[-b:, :].mean(), t[:, :b].mean(), t[:, -b:].mean()]
    return float(np.mean(parts))


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"n": 0}
    return {
        "n": int(len(a)),
        "mean": round(float(a.mean()), 4),
        "std": round(float(a.std()), 4),
        "median": round(float(np.median(a)), 4),
        "p05": round(float(np.percentile(a, 5)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
    }


def area_cv(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    a = np.asarray(values, dtype=np.float64)
    m = float(a.mean())
    return float(a.std() / m) if m > 1e-9 else None


def auroc(scores: list[float], labels: list[int]) -> float | None:
    """Rank-based AUROC without sklearn. labels: 1 = positive (bad rectification)."""
    pairs = [(float(s), int(y)) for s, y in zip(scores, labels) if np.isfinite(s)]
    if not pairs:
        return None
    pos = sum(y for _, y in pairs)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        return None
    # average ranks, ties get mean rank
    order = sorted(range(len(pairs)), key=lambda i: pairs[i][0])
    ranks = np.zeros(len(pairs), dtype=np.float64)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and pairs[order[j + 1]][0] == pairs[order[i]][0]:
            j += 1
        rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    pos_rank_sum = sum(ranks[i] for i, (_, y) in enumerate(pairs) if y == 1)
    return float((pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg))
