"""Visual check: R3 vs R2 vs pseudo-GT corners, plus rectified outputs.

Panels are stacked as:
  top-left  original frame with GT (yellow) / R3 (green) / R2 (cyan) quads
  bottom    rectified tray using GT / R3 / R2 quads (480x297)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

import config as C
from rectify import geometry, metrics
from rectify.data import (build_remap, imread_u, imwrite_u, load_classes,
                          raw_to_sem, read_raw_mask)
from rectify.r3.evaluate import load_model, predict_real_frames

DEFAULT_STEMS = [
    # 8 held-out test frames
    "1005a", "2002a", "3004a", "4003a", "5006a", "6004a", "7010a", "8006a",
    # known hard frames from the R3 audit
    "8001a55", "8007a18", "5007a30", "6010a54",
]
COL_GT = (0, 255, 255)
COL_R3 = (0, 220, 0)
COL_R2 = (255, 200, 0)


def draw_quad(img: np.ndarray, quad: np.ndarray | None, color, label: str) -> None:
    if quad is None:
        return
    q = np.round(np.asarray(quad, dtype=np.float32)).astype(np.int32)
    cv2.polylines(img, [q], True, color, 2, cv2.LINE_AA)
    for p in q:
        cv2.circle(img, tuple(p), 4, color, -1, cv2.LINE_AA)
    x, y = q[0]
    cv2.putText(img, label, (int(x), max(12, int(y) - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color, 1, cv2.LINE_AA)


def warp_image(img: np.ndarray, quad: np.ndarray | None) -> np.ndarray:
    if quad is None:
        return np.full((C.OUT_H, C.OUT_W, 3), 40, np.uint8)
    dst = np.array([[0, 0], [C.OUT_W - 1, 0], [C.OUT_W - 1, C.OUT_H - 1],
                    [0, C.OUT_H - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(np.asarray(quad, dtype=np.float32), dst)
    return cv2.warpPerspective(img, H, (C.OUT_W, C.OUT_H), flags=cv2.INTER_LINEAR)


def label_bar(width: int, texts: list[str], height: int = 26) -> np.ndarray:
    bar = np.full((height, width, 3), 30, np.uint8)
    x = 8
    for text in texts:
        cv2.putText(bar, text, (x, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (230, 230, 230), 1, cv2.LINE_AA)
        x += 8 + int(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0])
    return bar


def make_panel(frame, gt_quad, r3_quad, r2_quad, errs, conf, stem) -> np.ndarray:
    scale = 1.6
    top = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    draw_quad(top, gt_quad * scale, COL_GT, "GT")
    draw_quad(top, r3_quad * scale, COL_R3, "R3")
    draw_quad(top, r2_quad * scale if r2_quad is not None else None, COL_R2, "R2")

    warps = [warp_image(frame, q) for q in (gt_quad, r3_quad, r2_quad)]
    gaps = 8
    row = np.full((C.OUT_H, C.OUT_W * 3 + gaps * 2, 3), 12, np.uint8)
    for i, w in enumerate(warps):
        x = i * (C.OUT_W + gaps)
        row[:, x:x + C.OUT_W] = w
    headers = label_bar(row.shape[1], ["rectified: GT", "R3", "R2"])

    width = max(top.shape[1], row.shape[1], 1100)
    info = label_bar(width, [
        f"{stem}  R3 err {errs[0]:.1f}px conf {conf:.3f}",
        f"R2 err {errs[1]:.1f}px" if errs[1] is not None else "R2 failed",
        "GT=yellow  R3=green  R2=cyan",
    ], height=28)

    canvas = np.full((top.shape[0] + headers.shape[0] + row.shape[0] + info.shape[0] + 16,
                      width, 3), 12, np.uint8)
    canvas[:top.shape[0], :top.shape[1]] = top
    canvas[top.shape[0]:top.shape[0] + info.shape[0], :] = info
    y = top.shape[0] + info.shape[0] + 4
    canvas[y:y + headers.shape[0], :headers.shape[1]] = headers
    y += headers.shape[0]
    canvas[y:y + row.shape[0], :row.shape[1]] = row
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(C.PROJECT / "checkpoints" / "r3" / "best.pt"))
    ap.add_argument("--stems", default=",".join(DEFAULT_STEMS))
    ap.add_argument("--out", default=str(C.RESULTS / "figures_r3"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(Path(args.checkpoint), device)
    remap = build_remap(load_classes())
    labels = json.loads((C.RESULTS / "r3_labels.json").read_text(encoding="utf-8"))
    by_stem = {r["stem"]: r for r in labels["train"] + labels["test"]}

    stems = [s.strip() for s in args.stems.split(",") if s.strip()]
    stems = [s for s in stems if s in by_stem]
    frames, gt_quads = [], []
    for stem in stems:
        rec = by_stem[stem]
        frames.append(imread_u(Path(rec["image"])))
        gt_quads.append(np.asarray(rec["quad"], dtype=np.float32))

    preds, confs = predict_real_frames(model, [Path(by_stem[s]["image"]) for s in stems], device)

    for stem, frame, gt, pred, conf in zip(stems, frames, gt_quads, preds, confs):
        sem = raw_to_sem(read_raw_mask(Path(by_stem[stem]["mask"])), remap)
        r2_quad, r2_method, _, _ = geometry.fit_quad_r2(frame, sem)
        r3_px, _ = metrics.corner_error(pred, gt)
        r2_px = metrics.corner_error(r2_quad, gt)[0] if r2_quad is not None else None
        panel = make_panel(frame, gt, pred, r2_quad, (r3_px, r2_px), float(conf), stem)
        imwrite_u(out_dir / f"{stem}_panel.jpg", panel)
        print(f"{stem}: R3 {r3_px:.2f}px conf {conf:.3f} | R2 "
              f"{'—' if r2_px is None else f'{r2_px:.2f}px'} ({r2_method})")
    print(f"figures -> {out_dir}")


if __name__ == "__main__":
    main()
