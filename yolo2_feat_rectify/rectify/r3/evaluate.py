"""R3 evaluation: synthetic views with known H, and real frames vs pseudo-GT."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import config as C
from rectify import metrics
from rectify.data import (build_remap, imread_u, load_classes, raw_to_sem,
                          read_raw_mask)
from rectify.r3.dataset import to_tensor
from rectify.r3.labels import CANVAS_H, CANVAS_W
from rectify.r3.model import CornerNet, soft_argmax
from rectify.r3.train import cells_to_px
from rectify.synthetic import make_views

GOOD_NORM = 0.05  # same "good rectification" threshold as the R2 AUROC


def load_model(path: Path, device: torch.device) -> CornerNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = CornerNet(pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model


@torch.no_grad()
def predict_canvas(model: CornerNet, images: list[np.ndarray],
                   device: torch.device, batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """images: BGR uint8, already 512x320. Returns (N,4,2) canvas px + (N,) confidence."""
    px_parts, conf_parts = [], []
    for i in range(0, len(images), batch_size):
        tensors = [to_tensor(img) for img in images[i:i + batch_size]]
        batch = torch.stack(tensors).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(batch)
        coords, peak = soft_argmax(logits.float())
        px_parts.append(cells_to_px(coords).cpu().numpy())
        conf_parts.append(peak.mean(dim=1).cpu().numpy())
    if not px_parts:
        return np.zeros((0, 4, 2), np.float32), np.zeros((0,), np.float32)
    return np.concatenate(px_parts), np.concatenate(conf_parts)


def predict_real_frames(model, paths: list[Path], device) -> tuple[list[np.ndarray], np.ndarray]:
    """Predict corners directly on original frames; returns coords in original pixels."""
    imgs_canvas = []
    sizes = []
    for p in paths:
        frame = imread_u(p)
        h, w = frame.shape[:2]
        sizes.append((w, h))
        imgs_canvas.append(cv2.resize(frame, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_LINEAR))
    pred_canvas, conf = predict_canvas(model, imgs_canvas, device)
    out = []
    for q, (w, h) in zip(pred_canvas, sizes):
        out.append(q * np.array([w / CANVAS_W, h / CANVAS_H], dtype=np.float32))
    return out, conf


def _row(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    return metrics.corner_error(pred, gt)


def eval_synthetic(model, records: dict, device, image_filter=None) -> list[dict]:
    """Six benchmark views per frame (make_views), corners vs transformed pseudo-GT."""
    by_image = {r["image"]: r for r in records["train"] + records["test"]}
    remap = build_remap(load_classes())
    rows = []
    paths = sorted(by_image)
    if image_filter is not None:
        paths = [p for p in paths if image_filter(by_image[p])]
    for i, image_path in enumerate(paths):
        rec = by_image[image_path]
        frame = imread_u(Path(image_path))
        sem = raw_to_sem(read_raw_mask(Path(rec["mask"])), remap)
        gt_quad = np.asarray(rec["quad"], dtype=np.float32)
        views = make_views(frame, sem, gt_quad)
        preds, confs = predict_canvas(model, [v["image"] for v in views], device)
        for v, pred, conf in zip(views, preds, confs):
            px, norm = _row(pred, v["gt_quad"])
            rows.append({"image": Path(image_path).name, "stem": rec["stem"],
                         "scene": rec["scene"], "split": rec["split"], "view": v["name"],
                         "corner_px": round(px, 3), "corner_norm": round(norm, 5),
                         "conf": round(float(conf), 4)})
    return rows


def eval_real(model, records: dict, device, split: str | None = "train") -> list[dict]:
    rows = []
    picked = []
    for r in records["train"] + records["test"]:
        if split is not None and r["split"] != split:
            continue
        if not r.get("quad"):
            continue
        picked.append(r)
    t0 = time.time()
    preds, confs = predict_real_frames(model, [Path(r["image"]) for r in picked], device)
    elapsed = time.time() - t0
    for r, pred, conf in zip(picked, preds, confs):
        px, norm = _row(pred, np.asarray(r["quad"], dtype=np.float32))
        rows.append({"stem": r["stem"], "scene": r["scene"], "split": r["split"],
                     "corner_px": round(px, 3), "corner_norm": round(norm, 5),
                     "conf": round(float(conf), 4)})
    print(f"real frames: {len(picked)} in {elapsed:.1f}s "
          f"({1000 * elapsed / max(len(picked), 1):.1f} ms/frame)")
    return rows


def summarize_rows(rows: list[dict], conf_thr: float = 0.05) -> dict:
    px = [r["corner_px"] for r in rows]
    norm = [r["corner_norm"] for r in rows]
    conf = np.array([r["conf"] for r in rows], dtype=np.float64)
    good = [1 if n <= GOOD_NORM else 0 for n in norm]
    passed = [r for r in rows if r["conf"] >= conf_thr]
    return {
        "n": len(rows),
        "corner_px": metrics.summarize(px),
        "corner_norm": metrics.summarize(norm),
        "median_px": float(np.median(px)) if px else None,
        "mean_px": float(np.mean(px)) if px else None,
        "good_rate": round(sum(good) / len(good), 4) if good else None,
        "conf_auroc_good": metrics.auroc(list(conf), good),
        "conf_median": round(float(np.median(conf)), 4) if len(conf) else None,
        "conf_thr": conf_thr,
        "pass_conf_rate": round(len(passed) / len(rows), 4) if rows else None,
        "pass_corner_px_median": float(np.median([r["corner_px"] for r in passed]))
        if passed else None,
    }


def save(rows_syn: list[dict], rows_real: list[dict], out_dir: Path,
         conf_thr: float = 0.05) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "r3_synthetic_records.json").write_text(
        json.dumps(rows_syn, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "r3_real_records.json").write_text(
        json.dumps(rows_real, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = {
        "synthetic_all": summarize_rows(rows_syn, conf_thr),
        "synthetic_test": summarize_rows([r for r in rows_syn if r["split"] == "test"], conf_thr),
        "real_all": summarize_rows(rows_real, conf_thr),
        "real_test": summarize_rows([r for r in rows_real if r["split"] == "test"], conf_thr),
    }
    (out_dir / "r3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    return summary
