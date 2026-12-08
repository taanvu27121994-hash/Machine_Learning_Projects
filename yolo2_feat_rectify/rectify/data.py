"""Data loading, class remapping, pseudo-ground-truth corners, and ONNX masks."""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

import config as C


# ---------------------------------------------------------------------------
# Unicode-safe image I/O (Windows + Chinese paths)
# ---------------------------------------------------------------------------
def imread_u(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise ValueError(f"无法读取图片: {path}")
    return img


def imwrite_u(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in {".jpg", ".jpeg"} else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise OSError(f"无法编码图片: {path}")
    buf.tofile(str(path))


def read_raw_mask(path: Path) -> np.ndarray:
    """Raw course mask: 256x416x3 uint8, the three channels hold the same class id."""
    mask = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"无法读取掩码: {path}")
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(np.uint8)


# ---------------------------------------------------------------------------
# Class schema / remap
# ---------------------------------------------------------------------------
def load_classes(path: Path | None = None) -> list[dict]:
    path = path or C.SEM_CLASSES
    return json.loads(path.read_text(encoding="utf-8"))


def build_remap(classes: list[dict]) -> np.ndarray:
    """43 raw ids -> 34 project ids; unknown ids become 255 (ignore)."""
    remap = np.full(256, 255, dtype=np.uint8)
    for entry in classes:
        if "original_id" in entry:
            remap[int(entry["original_id"])] = int(entry["id"])
    remap[0] = C.BACKGROUND_ID
    remap[1] = C.TRAY_ID
    remap[2] = C.CUTLERY_ID
    return remap


def raw_to_sem(raw: np.ndarray, remap: np.ndarray) -> np.ndarray:
    return remap[raw]


def tray_binary(sem: np.ndarray) -> np.ndarray:
    return (sem == C.TRAY_ID).astype(np.uint8)


def tray_extent(sem: np.ndarray) -> np.ndarray:
    """Tray + food, excluding cutlery that may protrude outside the tray."""
    return ((sem > 0) & (sem != C.CUTLERY_ID)).astype(np.uint8)


def scene_of(stem: str) -> str:
    """1001a01 -> 1001a ; 1005a -> 1005a."""
    stem = Path(stem).stem
    return stem[:5] if len(stem) >= 5 else stem


def list_images(folder: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)


# ---------------------------------------------------------------------------
# Quad ordering (same convention as the baseline project)
# ---------------------------------------------------------------------------
def order_quad_landscape(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]

    e01 = float(np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[3] - pts[2]))
    e12 = float(np.linalg.norm(pts[2] - pts[1]) + np.linalg.norm(pts[0] - pts[3]))
    if e12 > e01:
        pts = np.roll(pts, -1, axis=0)

    top_y_a = 0.5 * (pts[0, 1] + pts[1, 1])
    top_y_b = 0.5 * (pts[2, 1] + pts[3, 1])
    if top_y_b < top_y_a or (abs(top_y_b - top_y_a) < 1e-3 and pts[2, 0] < pts[0, 0]):
        pts = np.roll(pts, 2, axis=0)
    return pts.astype(np.float32)


# ---------------------------------------------------------------------------
# Pseudo ground-truth corners from a true tray mask
# ---------------------------------------------------------------------------
def pseudo_gt_quad(tray_mask: np.ndarray) -> tuple[np.ndarray | None, str]:
    """Robust four-corner reference from a true tray mask.

    Uses approxPolyDP on the convex hull of all tray pixels.  If no clean
    quadrilateral is found, falls back to minAreaRect (flagged accordingly).
    """
    ys, xs = np.where(tray_mask > 0)
    if len(xs) < 50:
        return None, "too_few_pixels"
    pts = np.column_stack((xs, ys)).astype(np.float32)
    hull = cv2.convexHull(pts)
    peri = float(cv2.arcLength(hull, True))
    for eps in (0.008, 0.012, 0.016, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = order_quad_landscape(approx.reshape(4, 2))
            if _quad_sane(quad):
                return quad, f"approxPolyDP_{eps:g}"
    rect = cv2.minAreaRect(hull)
    quad = order_quad_landscape(cv2.boxPoints(rect).astype(np.float32))
    return quad, "minAreaRect_hull"


def _quad_sane(quad: np.ndarray) -> bool:
    if not np.isfinite(quad).all():
        return False
    edges = [float(np.linalg.norm(quad[(i + 1) % 4] - quad[i])) for i in range(4)]
    return min(edges) > 30.0 and max(edges) < 1e5 and cv2.isContourConvex(np.round(quad).astype(np.int32))


# ---------------------------------------------------------------------------
# Semantic ONNX predictor (v2 uint8 model from yolo2)
# ---------------------------------------------------------------------------
class SemanticPredictor:
    def __init__(self, model_path: Path | None = None, imgsz: int = C.SEM_IMGSZ):
        self.model_path = Path(model_path or C.SEM_ONNX)
        self.imgsz = imgsz
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(os.cpu_count() or 1, 4))
        self.session = ort.InferenceSession(str(self.model_path), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        ratio = min(self.imgsz / h, self.imgsz / w)
        sw, sh = max(1, round(w * ratio)), max(1, round(h * ratio))
        pad_x = (self.imgsz - sw) % C.SEM_STRIDE
        pad_y = (self.imgsz - sh) % C.SEM_STRIDE
        left, top = round(pad_x / 2 - 0.1), round(pad_y / 2 - 0.1)
        resized = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(resized, top, pad_y - top, left, pad_x - left,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
        result = self.session.run(None, {self.input_name: chw[None]})[0]
        if result.ndim == 4:
            result = result[0]
        elif result.ndim == 3 and result.shape[0] == 1:
            result = result[0]
        labels = result[top:top + sh, left:left + sw]
        if labels.dtype != np.uint8:
            labels = labels.astype(np.uint8)
        return cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST)
