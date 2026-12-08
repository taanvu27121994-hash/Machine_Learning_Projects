"""Torch dataset: random-homography views + four-corner heatmap targets."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import config as C
from rectify.data import imread_u
from rectify.r3.labels import (CANVAS_H, CANVAS_W, HM_H, HM_W, HM_STRIDE,
                               apply_h, corners_inside, sample_homography,
                               warp_frame)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def make_heatmaps(corners: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """(4, 2) canvas-pixel corners -> (4, HM_H, HM_W) Gaussian heatmaps."""
    hm = np.zeros((4, HM_H, HM_W), dtype=np.float32)
    xs = np.arange(HM_W, dtype=np.float32)[None, :]
    ys = np.arange(HM_H, dtype=np.float32)[:, None]
    for i, (x, y) in enumerate(np.asarray(corners, dtype=np.float32)):
        cx = (x + 0.5) / HM_STRIDE - 0.5
        cy = (y + 0.5) / HM_STRIDE - 0.5
        hm[i] = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma * sigma))
    return hm


def to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    rgb = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))


class CornerDataset(Dataset):
    """Each item: random perspective view of a labeled frame + exact corners.

    The original frame is first resized to the 512x320 canvas, then warped by
    the sampled homography; the pseudo-GT quad follows the same two transforms,
    so labels are exact for the synthetic view.
    """

    def __init__(self, records: list[dict], seed: int = 0, near_identity_prob: float = 0.25):
        self.records = [r for r in records if r.get("trainable") and r.get("quad")]
        self.seed = seed
        self.near_identity_prob = near_identity_prob
        self.epoch = 0
        self.images: list[np.ndarray] = []
        self.quads: list[np.ndarray] = []
        self.sizes: list[tuple[float, float]] = []
        for r in self.records:
            img = imread_u(Path(r["image"]), cv2.IMREAD_COLOR)
            self.sizes.append((float(img.shape[1]), float(img.shape[0])))
            self.images.append(cv2.resize(img, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_LINEAR))
            self.quads.append(np.asarray(r["quad"], dtype=np.float32))

    def __len__(self) -> int:
        return len(self.records)

    def _sample(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng((self.seed, self.epoch, idx))
        near = bool(rng.random() < self.near_identity_prob)
        # Original frame -> canvas scale.
        src_w, src_h = self.sizes[idx]
        quad = self.quads[idx] * np.array([CANVAS_W / src_w, CANVAS_H / src_h], dtype=np.float32)
        img = self.images[idx]
        for _ in range(8):
            H = sample_homography(rng, near_identity=near)
            q = apply_h(H, quad)
            if corners_inside(q, margin=0.5):
                return warp_frame(img, H), q
            near = True  # fall back to gentler views if corners leave the canvas
        H = sample_homography(rng, near_identity=True)
        return warp_frame(img, H), apply_h(H, quad)

    def __getitem__(self, idx: int):
        img, corners = self._sample(idx)
        hm = make_heatmaps(corners)
        return {
            "image": to_tensor(img),
            "heatmaps": torch.from_numpy(hm),
            "corners": torch.from_numpy(corners / np.array([CANVAS_W, CANVAS_H],
                                                           dtype=np.float32).reshape(1, 2)),
        }


class FixedViewsDataset(Dataset):
    """Deterministic views for per-epoch validation (seeded, not the eval protocol)."""

    def __init__(self, records: list[dict], views: int = 4, seed: int = 12345):
        self.records = [r for r in records if r.get("trainable") and r.get("quad")]
        self.views = views
        self.seed = seed
        self.images, self.sizes, self.quads = [], [], []
        for r in self.records:
            img = imread_u(Path(r["image"]), cv2.IMREAD_COLOR)
            self.sizes.append((float(img.shape[1]), float(img.shape[0])))
            self.images.append(cv2.resize(img, (CANVAS_W, CANVAS_H)))
            self.quads.append(np.asarray(r["quad"], dtype=np.float32))

    def __len__(self) -> int:
        return len(self.records) * self.views

    def __getitem__(self, i: int):
        idx, v = divmod(i, self.views)
        rng = np.random.default_rng((self.seed, idx, v))
        src_w, src_h = self.sizes[idx]
        quad = self.quads[idx] * np.array([CANVAS_W / src_w, CANVAS_H / src_h], dtype=np.float32)
        near = bool(rng.random() < 0.5)
        for _ in range(8):
            H = sample_homography(rng, near_identity=near)
            q = apply_h(H, quad)
            if corners_inside(q, margin=0.5):
                break
            near = True
        return {
            "image": to_tensor(warp_frame(self.images[idx], H)),
            "heatmaps": torch.from_numpy(make_heatmaps(q)),
            "corners": torch.from_numpy(q / np.array([CANVAS_W, CANVAS_H],
                                                     dtype=np.float32).reshape(1, 2)),
        }


def load_records(labels_path: Path) -> dict:
    return json.loads(Path(labels_path).read_text(encoding="utf-8"))
