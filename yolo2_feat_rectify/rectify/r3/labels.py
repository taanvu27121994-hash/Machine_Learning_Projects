"""R3 labels: pseudo-GT corner quads and homography-sampled training views.

Training views are produced by warping an original frame with a random
homography.  Because the homography is known, the transformed pseudo-GT
corners are exact labels for the warped image -- this is the only source of
1-2 px supervision available (the original frames themselves only carry the
approxPolyDP pseudo reference, ~10-20 px error).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

import config as C
from rectify.data import (build_remap, list_images, load_classes, pseudo_gt_quad,
                          raw_to_sem, read_raw_mask, scene_of, tray_binary)

# Same canvas as the synthetic benchmark in rectify/synthetic.py so R3 scores
# are directly comparable with the existing baseline / R2 numbers.
CANVAS_W = 512
CANVAS_H = 320
HM_STRIDE = 4
HM_W = CANVAS_W // HM_STRIDE
HM_H = CANVAS_H // HM_STRIDE


def make_remap() -> np.ndarray:
    return build_remap(load_classes())


def label_frame(img_path: Path, mask_path: Path, remap: np.ndarray) -> dict:
    raw = read_raw_mask(mask_path)
    sem = raw_to_sem(raw, remap)
    tray = tray_binary(sem)
    quad, method = pseudo_gt_quad(tray)
    rec = {
        "stem": img_path.stem,
        "scene": scene_of(img_path.stem),
        "image": str(img_path),
        "mask": str(mask_path),
        "method": method,
        "n_tray_px": int(tray.sum()),
        "trainable": bool(quad is not None and method.startswith("approxPolyDP")),
        "quad": None if quad is None else np.round(quad, 2).tolist(),
    }
    return rec


def build_label_records(out_path: Path | None = None) -> dict:
    """Label every train + test frame; returns {"train": [...], "test": [...]}."""
    remap = make_remap()
    records: dict[str, list[dict]] = {"train": [], "test": []}
    for split, img_dir, mask_dir in (
        ("train", C.TRAIN_IMG, C.TRAIN_MASK),
        ("test", C.TEST_IMG, C.TEST_MASK),
    ):
        for img_path in list_images(img_dir):
            mask_path = mask_dir / (img_path.stem + ".png")
            if not mask_path.exists():
                continue
            rec = label_frame(img_path, mask_path, remap)
            rec["split"] = split
            records[split].append(rec)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    return records


def label_stats(records: dict) -> dict:
    out = {}
    for split, rows in records.items():
        n = len(rows)
        ok = sum(r["trainable"] for r in rows)
        methods: dict[str, int] = {}
        for r in rows:
            key = "approxPolyDP" if r["method"].startswith("approxPolyDP") else r["method"]
            methods[key] = methods.get(key, 0) + 1
        scenes: dict[str, int] = {}
        for r in rows:
            scenes[r["scene"]] = scenes.get(r["scene"], 0) + 1
        out[split] = {
            "n": n,
            "trainable": ok,
            "trainable_rate": round(ok / n, 4) if n else None,
            "methods": methods,
            "scenes": scenes,
        }
    return out


# ---------------------------------------------------------------------------
# Random homography sampling: source frame -> 512x320 canvas
# ---------------------------------------------------------------------------
def _rect_pts(w: float, h: float, cx: float, cy: float, theta: float,
              scale: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    base = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]],
                    dtype=np.float32)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    return base @ rot.T * scale + np.array([cx, cy], dtype=np.float32)


def sample_homography(rng: np.random.Generator, near_identity: bool = False) -> np.ndarray:
    """Random perspective warp of a 416x256 frame onto the 512x320 canvas.

    near_identity draws mild, close-to-overhead views (matches real frames);
    otherwise rotation / scale / shift / perspective jitter are wider.
    """
    if near_identity:
        rot = rng.uniform(-3.0, 3.0)
        scale = rng.uniform(0.97, 1.05)
        shift = 0.02
        jitter = 0.012
    else:
        rot = rng.uniform(-14.0, 14.0)
        scale = rng.uniform(0.86, 1.20)
        shift = 0.05
        jitter = 0.05
    cx = CANVAS_W * (0.5 + rng.uniform(-shift, shift))
    cy = CANVAS_H * (0.5 + rng.uniform(-shift, shift))
    src = _rect_pts(CANVAS_W, CANVAS_H, cx, cy, np.deg2rad(rot), scale)
    src[:, 0] += rng.normal(0.0, jitter * CANVAS_W, size=4)
    src[:, 1] += rng.normal(0.0, jitter * CANVAS_H, size=4)
    # Destination canvas corners, ordered TL, TR, BR, BL.
    dst = np.array([[0, 0], [CANVAS_W, 0], [CANVAS_W, CANVAS_H], [0, CANVAS_H]],
                   dtype=np.float32)
    return cv2.getPerspectiveTransform(src.astype(np.float32), dst)


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    hp = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float32)]) @ H.T
    return (hp[:, :2] / np.maximum(hp[:, 2:3], 1e-8)).astype(np.float32)


def warp_frame(img: np.ndarray, H: np.ndarray) -> np.ndarray:
    return cv2.warpPerspective(img, H, (CANVAS_W, CANVAS_H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(10, 10, 10))


def corners_inside(quad: np.ndarray, margin: float = 1.0) -> bool:
    q = np.asarray(quad, dtype=np.float32)
    return bool((q[:, 0] >= -margin).all() and (q[:, 0] <= CANVAS_W - 1 + margin).all()
                and (q[:, 1] >= -margin).all() and (q[:, 1] <= CANVAS_H - 1 + margin).all())
