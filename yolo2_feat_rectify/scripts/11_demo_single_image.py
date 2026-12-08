"""Single-image R3 demo: predict four tray corners, save overlay + rectified view."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

import config as C
from rectify.data import imread_u, imwrite_u
from rectify.r3.evaluate import load_model, predict_real_frames


def draw_quad(img: np.ndarray, quad: np.ndarray, color, label: str) -> None:
    q = np.round(np.asarray(quad, dtype=np.float32)).astype(np.int32)
    cv2.polylines(img, [q], True, color, 2, cv2.LINE_AA)
    for p in q:
        cv2.circle(img, tuple(p), 5, color, -1, cv2.LINE_AA)
    x, y = q[0]
    cv2.putText(img, label, (int(x), max(14, int(y) - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, color, 2, cv2.LINE_AA)


def warp_image(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    dst = np.array([[0, 0], [C.OUT_W - 1, 0], [C.OUT_W - 1, C.OUT_H - 1],
                    [0, C.OUT_H - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(np.asarray(quad, dtype=np.float32), dst)
    return cv2.warpPerspective(img, H, (C.OUT_W, C.OUT_H), flags=cv2.INTER_LINEAR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--checkpoint", default=str(C.PROJECT / "checkpoints" / "r3" / "best.pt"))
    ap.add_argument("--out", default=str(C.RESULTS / "demo_r3"))
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        raise SystemExit(f"图片不存在: {img_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(Path(args.checkpoint), device)
    frame = imread_u(img_path)
    (quad,), (conf,) = predict_real_frames(model, [img_path], device)

    scale = 1.6
    top = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    draw_quad(top, quad * scale, (0, 220, 0), "R3")
    bottom = warp_image(frame, quad)

    width = max(top.shape[1], bottom.shape[1] + 16, 640)
    info = np.full((30, width, 3), 28, np.uint8)
    cv2.putText(info, f"{img_path.stem}  conf {conf:.3f}  tray -> {C.OUT_W}x{C.OUT_H}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
    canvas = np.full((top.shape[0] + info.shape[0] + bottom.shape[0] + 12, width, 3),
                     12, np.uint8)
    canvas[:top.shape[0], :top.shape[1]] = top
    y = top.shape[0]
    canvas[y:y + info.shape[0], :] = info
    y += info.shape[0] + 4
    canvas[y:y + bottom.shape[0], :bottom.shape[1]] = bottom

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{img_path.stem}_r3.jpg"
    imwrite_u(out_path, canvas)

    print("四角坐标 (原图像素, TL/TR/BR/BL):")
    for i, (x, y_) in enumerate(quad):
        print(f"  P{i}: ({x:.1f}, {y_:.1f})")
    print(f"置信度: {conf:.4f}")
    print(f"输出: {out_path}")
    if not args.no_open:
        try:
            import os
            os.startfile(str(out_path))  # type: ignore[attr-defined]
        except Exception:
            pass


if __name__ == "__main__":
    main()
