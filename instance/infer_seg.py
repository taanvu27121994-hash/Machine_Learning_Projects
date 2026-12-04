"""Offline CPU ONNX inference for YOLO26n-seg food instance segmentation."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
import time

import cv2
import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DEFAULT_MODEL = PROJECT / "runs_v2" / "inst_seg_512" / "food_yolo26n_seg.onnx"
DEFAULT_CLASSES = PROJECT / "detection" / "model" / "classes.json"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg"}
PREVIEW = "YOLO26n-seg Instance Segmentation  |  Q / Esc to exit"
COLORS = ((83, 208, 250), (119, 211, 98), (242, 156, 86), (190, 118, 231),
          (159, 220, 255), (227, 170, 145), (135, 126, 249), (209, 221, 97))


def _class_aware_nms(boxes: np.ndarray, scores: np.ndarray, cats: np.ndarray, iou_thr: float = 0.5) -> list[int]:
    order = np.argsort(-scores, kind="stable")
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    kept = []
    while len(order) and len(kept) < 50:
        best, rem = int(order[0]), order[1:]
        kept.append(best)
        ul = np.maximum(boxes[best, :2], boxes[rem, :2])
        lr = np.minimum(boxes[best, 2:], boxes[rem, 2:])
        inter = np.maximum(0.0, lr - ul).prod(axis=1)
        union = areas[best] + areas[rem] - inter
        ov = inter / np.maximum(union, 1e-7)
        order = rem[(cats[rem] != cats[best]) | (ov <= iou_thr)]
    return kept


class InstanceSegmenter:
    """CPU ONNX runner for YOLO26n-seg (imgsz=512, overlap_mask=False)."""

    def __init__(self, model_path: Path | None = None, classes_path: Path | None = None, conf: float = 0.25):
        self.conf = conf
        self.names = json.loads((classes_path or DEFAULT_CLASSES).read_text(encoding="utf-8"))
        self.nc = len(self.names)
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = min(4, os.cpu_count() or 1)
        chosen = Path(model_path) if model_path is not None else DEFAULT_MODEL
        self.session = ort.InferenceSession(str(chosen), sess_options=cfg, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.size = 512

    def predict(self, frame: np.ndarray) -> tuple[list[dict], list[np.ndarray]]:
        h, w = frame.shape[:2]
        scale = min(self.size / w, self.size / h)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        pw, ph = (self.size - rw) % 32, (self.size - rh) % 32
        left, top = round(pw / 2 - 0.1), round(ph / 2 - 0.1)

        resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(resized, top, ph - top, left, pw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        inp_h, inp_w = padded.shape[:2]
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)

        out0, proto = self.session.run(None, {self.input_name: tensor[None]})
        raw = out0[0].T  # (N, 4 + nc + 32)
        scores_mat = raw[:, 4 : 4 + self.nc]
        cats = scores_mat.argmax(axis=1)
        scores = scores_mat[np.arange(len(raw)), cats]
        valid = (scores > self.conf) & np.isfinite(raw).all(axis=1)
        if not np.any(valid):
            return [], []

        raw = raw[valid]
        cats = cats[valid]
        scores = scores[valid]
        xywh = raw[:, :4]
        half = xywh[:, 2:] * 0.5
        corners = np.concatenate((xywh[:, :2] - half, xywh[:, :2] + half), axis=1)
        coeffs = raw[:, 4 + self.nc :]  # (K, 32)

        proto_map = proto[0]  # (32, mh, mw)
        _, mh, mw = proto_map.shape
        proto_flat = proto_map.reshape(proto_map.shape[0], -1)

        instances, masks = [], []
        for idx in _class_aware_nms(corners, scores, cats):
            bx1, by1, bx2, by2 = corners[idx]
            # Decode prototype linear combination -> sigmoid probability -> crop to bbox
            logits = (coeffs[idx] @ proto_flat).reshape(mh, mw)
            prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            prob_padded = cv2.resize(prob.astype(np.float32), (inp_w, inp_h), interpolation=cv2.INTER_LINEAR)
            prob_unpad = prob_padded[top : top + rh, left : left + rw]
            prob_orig = cv2.resize(prob_unpad, (w, h), interpolation=cv2.INTER_LINEAR)

            ox1, ox2 = np.clip((np.array([bx1, bx2]) - left) / scale, 0, w)
            oy1, oy2 = np.clip((np.array([by1, by2]) - top) / scale, 0, h)
            ix1, iy1, ix2, iy2 = int(np.floor(ox1)), int(np.floor(oy1)), int(np.ceil(ox2)), int(np.ceil(oy2))
            if ix2 <= ix1 or iy2 <= iy1:
                continue

            mask_bin = np.zeros((h, w), dtype=bool)
            mask_bin[iy1:iy2, ix1:ix2] = prob_orig[iy1:iy2, ix1:ix2] > 0.5
            px_area = int(mask_bin.sum())
            if px_area == 0:
                continue

            cid = int(cats[idx])
            info = self.names[cid]
            instances.append({
                "class_id": cid,
                "class_name": info["name"],
                "label_zh": info["label_zh"],
                "confidence": round(float(scores[idx]), 4),
                "box_xyxy": [round(float(v), 2) for v in (ox1, oy1, ox2, oy2)],
                "mask_pixels": px_area,
            })
            masks.append(mask_bin)
        return instances, masks


def paint_instances(frame: np.ndarray, instances: list[dict], masks: list[np.ndarray]) -> np.ndarray:
    out = frame.copy()
    for i, (inst, m) in enumerate(zip(instances, masks)):
        color = np.array(COLORS[(inst["class_id"] + i) % len(COLORS)], dtype=np.uint8)
        out[m] = (0.52 * out[m] + 0.48 * color).astype(np.uint8)
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, tuple(int(v) for v in color), 2, cv2.LINE_AA)
    for inst in instances:
        x1, y1, x2, y2 = [int(round(v)) for v in inst["box_xyxy"]]
        color = COLORS[inst["class_id"] % len(COLORS)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
        txt = f"{inst['class_name']} {inst['confidence']:.2f}"
        cv2.putText(out, txt, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def _open_preview(img: np.ndarray) -> None:
    cv2.namedWindow(PREVIEW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    h, w = img.shape[:2]
    scale = min(1100 / w, 720 / h, 1.8)
    cv2.resizeWindow(PREVIEW, max(1, round(w * scale)), max(1, round(h * scale)))


def _preview_closed() -> bool:
    key = cv2.waitKey(1) & 0xFF
    return key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(PREVIEW, cv2.WND_PROP_VISIBLE) < 1


def _choose_file() -> Path | None:
    import tkinter as tk
    from tkinter import filedialog

    for tcl in (PROJECT / "runtime" / "tcl", ROOT / "runtime" / "tcl"):
        if tcl.is_dir():
            os.environ.setdefault("TCL_LIBRARY", str(tcl / "tcl8.6"))
            os.environ.setdefault("TK_LIBRARY", str(tcl / "tk8.6"))
            break
    root = tk.Tk()
    root.withdraw()
    try:
        sel = filedialog.askopenfilename(
            parent=root,
            title="选择要做实例分割的图片或视频",
            filetypes=[("图片或视频", " ".join(f"*{ext}" for ext in sorted(IMAGE_EXT | VIDEO_EXT))), ("所有文件", "*.*")],
        )
    finally:
        root.destroy()
    return Path(sel) if sel else None


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO26n-seg CPU ONNX 实例分割推理")
    parser.add_argument("source", nargs="?", type=Path, help="图片或视频路径")
    parser.add_argument("--demo", action="store_true", help="运行内置示例餐盘图片")
    parser.add_argument("--model", type=Path, default=None, help="自定义 ONNX 模型路径")
    parser.add_argument("--classes", type=Path, default=None, help="类别 JSON 路径")
    parser.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    parser.add_argument("--output", type=Path, default=ROOT / "实例分割结果", help="输出目录")
    parser.add_argument("--preview", action="store_true", help="弹窗预览")
    args = parser.parse_args()

    src = args.source
    if args.demo:
        for cand in (PROJECT / "示例测试图" / "1005a.jpg", PROJECT / "detection" / "示例" / "餐盘.jpg"):
            if cand.is_file():
                src = cand
                break
    elif src is None:
        src = _choose_file()
    if src is None:
        return
    src = src.expanduser().resolve(strict=True)

    runner = InstanceSegmenter(args.model, args.classes, conf=args.conf)
    args.output.mkdir(parents=True, exist_ok=True)
    out_dir = Path(mkdtemp(prefix=f"{src.stem}_{datetime.now():%Y%m%d_%H%M%S}_", dir=args.output))

    if src.suffix.lower() in IMAGE_EXT:
        frame = cv2.imdecode(np.frombuffer(src.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"无法读取图片：{src}")
        insts, masks = runner.predict(frame)
        vis = paint_instances(frame, insts, masks)
        ok, enc = cv2.imencode(".jpg", vis)
        if not ok:
            raise OSError("编码输出图像失败")
        (out_dir / "实例分割结果.jpg").write_bytes(enc.tobytes())
        (out_dir / "实例详情.json").write_text(
            json.dumps(
                {"source": src.name, "counts": dict(Counter(x["label_zh"] for x in insts)), "instances": insts},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"YOLO26n-seg 识别到 {len(insts)} 个实例，结果保存至：{out_dir}", flush=True)
        for x in insts:
            print(f"  - {x['label_zh']} ({x['class_name']}): conf={x['confidence']:.2f}, pixels={x['mask_pixels']}")
        if args.preview:
            try:
                _open_preview(vis)
                cv2.imshow(PREVIEW, vis)
                while not _preview_closed():
                    time.sleep(0.02)
            finally:
                cv2.destroyAllWindows()
    elif src.suffix.lower() in VIDEO_EXT:
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise OSError(f"无法打开视频：{src}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else 25.0
        writer = None
        count = 0
        try:
            with (out_dir / "逐帧实例.jsonl").open("w", encoding="utf-8") as f:
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    insts, masks = runner.predict(frame)
                    vis = paint_instances(frame, insts, masks)
                    h, w = vis.shape[:2]
                    if h % 2 or w % 2:
                        vis = cv2.copyMakeBorder(vis, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
                    if writer is None:
                        writer = cv2.VideoWriter(str(out_dir / "实例分割视频.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (vis.shape[1], vis.shape[0]))
                        if args.preview:
                            _open_preview(vis)
                    writer.write(vis)
                    f.write(json.dumps({"frame": count, "instances": insts}, ensure_ascii=False) + "\n")
                    count += 1
                    if args.preview:
                        cv2.imshow(PREVIEW, vis)
                        if _preview_closed():
                            break
            print(f"视频实例分割完成（{count} 帧），保存至：{out_dir}", flush=True)
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if args.preview:
                cv2.destroyAllWindows()
    else:
        raise ValueError(f"不支持的文件格式：{src.suffix}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"实例分割失败: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
