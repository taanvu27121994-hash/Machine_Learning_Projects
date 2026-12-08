"""Known-homography synthetic views for rectification evaluation."""
from __future__ import annotations

import cv2
import numpy as np


CANVAS_W = 512
CANVAS_H = 320


def _view_specs() -> list[tuple[str, np.ndarray]]:
    """Six hand-set viewpoints on a 512x320 canvas (overhead + scale + rotation + 3D tilt)."""
    return [
        ("overhead_1.0x", np.array([[48, 32], [464, 32], [464, 288], [48, 288]], dtype=np.float32)),
        ("scale_0.86x_rot10", np.array([[72, 42], [448, 66], [424, 278], [50, 254]], dtype=np.float32)),
        ("closeup_1.15x", np.array([[18, 14], [496, 14], [496, 308], [18, 308]], dtype=np.float32)),
        ("pitch_forward_24deg", np.array([[96, 56], [416, 56], [482, 272], [30, 272]], dtype=np.float32)),
        ("yaw_pitch_oblique_left", np.array([[66, 36], [430, 78], [472, 278], [38, 250]], dtype=np.float32)),
        ("yaw_pitch_oblique_right", np.array([[84, 72], [448, 34], [476, 252], [40, 278]], dtype=np.float32)),
    ]


def transform_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    ones = np.ones((len(pts), 1), dtype=np.float32)
    hp = np.hstack([pts, ones]) @ H.T
    return (hp[:, :2] / np.maximum(hp[:, 2:3], 1e-8)).astype(np.float32)


def make_views(frame: np.ndarray, sem_mask: np.ndarray, gt_quad: np.ndarray) -> list[dict]:
    h, w = frame.shape[:2]
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    views = []
    for name, dst in _view_specs():
        if not cv2.isContourConvex(np.round(dst).astype(np.int32)):
            continue
        H = cv2.getPerspectiveTransform(src, dst)
        img_w = cv2.warpPerspective(frame, H, (CANVAS_W, CANVAS_H), flags=cv2.INTER_LINEAR,
                                    borderValue=(10, 10, 10))
        sem_w = cv2.warpPerspective(sem_mask, H, (CANVAS_W, CANVAS_H), flags=cv2.INTER_NEAREST,
                                    borderValue=0)
        gt_w = transform_points(H, gt_quad)
        # Keep only views where the tray remains inside the canvas (with a small margin)
        margin = 0.08
        if (gt_w[:, 0].min() < -margin * CANVAS_W or gt_w[:, 0].max() > (1 + margin) * CANVAS_W
                or gt_w[:, 1].min() < -margin * CANVAS_H or gt_w[:, 1].max() > (1 + margin) * CANVAS_H):
            continue
        views.append({"name": name, "image": img_w, "sem": sem_w, "gt_quad": gt_w, "H": H})
    return views
