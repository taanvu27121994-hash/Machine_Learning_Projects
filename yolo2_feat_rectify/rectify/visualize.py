"""Small visualisation helpers (English labels to avoid font issues on Windows)."""
from __future__ import annotations

import cv2
import numpy as np


def draw_quad(img: np.ndarray, quad: np.ndarray | None, color=(0, 255, 180), label: str = "") -> np.ndarray:
    out = img.copy()
    if quad is not None:
        q = np.round(np.asarray(quad, dtype=np.float32)).astype(np.int32)
        cv2.polylines(out, [q], True, color, 2, cv2.LINE_AA)
        for p in q:
            cv2.circle(out, tuple(p), 4, (0, 90, 255), -1)
    if label:
        cv2.putText(out, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def panel(frame: np.ndarray, res, title: str) -> np.ndarray:
    left = draw_quad(frame, res.quad_xy, label=f"{title} | {res.method} ok={res.quality_ok}")
    h = left.shape[0]
    if res.warped_img.shape[0] != h:
        scale = h / res.warped_img.shape[0]
        right = cv2.resize(res.warped_img, (int(res.warped_img.shape[1] * scale), h))
    else:
        right = res.warped_img
    return np.hstack([left, right])


def side_by_side(frame: np.ndarray, baseline_res, r2_res, title: str = "") -> np.ndarray:
    a = panel(frame, baseline_res, f"B {title}".strip())
    b = panel(frame, r2_res, f"R2 {title}".strip())
    w = max(a.shape[1], b.shape[1])
    if a.shape[1] < w:
        a = cv2.copyMakeBorder(a, 0, 0, 0, w - a.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20))
    if b.shape[1] < w:
        b = cv2.copyMakeBorder(b, 0, 0, 0, w - b.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20))
    return np.vstack([a, b])
