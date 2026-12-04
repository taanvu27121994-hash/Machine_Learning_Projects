"""Portable image, video and webcam inference for the food YOLO26n model."""
from __future__ import annotations

import argparse
import ast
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
MODEL_V2 = ROOT.parent / "runs_v2" / "det_v2_512" / "food_yolo26n_v2.onnx"
MODEL_V1 = ROOT / "model" / "food_yolo26n.onnx"
MODEL = MODEL_V2 if MODEL_V2.is_file() else MODEL_V1
LABELS = ROOT / "model" / "classes.json"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg"}
PREVIEW = "Food detection  |  Q / Esc to exit"
COLORS = ((83, 208, 250), (119, 211, 98), (242, 156, 86), (190, 118, 231),
          (159, 220, 255), (227, 170, 145), (135, 126, 249), (209, 221, 97))


def _infer_imgsz(session: ort.InferenceSession, default: int = 416) -> int:
    meta = session.get_modelmeta().custom_metadata_map
    raw = meta.get("imgsz")
    if raw:
        try:
            vals = ast.literal_eval(raw)
            if isinstance(vals, (list, tuple)) and vals:
                return int(max(vals))
            return int(vals)
        except (ValueError, SyntaxError, TypeError):
            pass
    return default


class Detector:
    def __init__(self, confidence, model_path=None):
        self.confidence = confidence
        self.names = json.loads(LABELS.read_text(encoding="utf-8"))
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = min(4, os.cpu_count() or 1)
        chosen = Path(model_path) if model_path is not None else MODEL
        self.session = ort.InferenceSession(str(chosen), sess_options=cfg,
                                            providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or len(inputs[0].shape) != 4 or inputs[0].shape[1] != 3:
            raise ValueError("模型输入尺寸或格式不兼容。")
        self.input_name = inputs[0].name
        self.size = _infer_imgsz(self.session, default=512 if chosen.name.endswith("_v2.onnx") else 416)

    def predict(self, frame):
        height, width = frame.shape[:2]
        scale = min(self.size / width, self.size / height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        pad_width = (self.size - resized_width) % 32
        pad_height = (self.size - resized_height) % 32
        left = round(pad_width / 2 - 0.1)
        top = round(pad_height / 2 - 0.1)
        resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(
            resized, top, pad_height - top,
            left, pad_width - left, cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
        tensor *= 1 / 255.0
        output = self.session.run(None, {self.input_name: tensor[None]})[0]
        if output.ndim != 3 or output.shape[:2] != (1, 4 + len(self.names)):
            raise ValueError(f"模型检测输出格式不兼容：{output.shape}")
        raw = output[0].T
        categories = raw[:, 4:].argmax(axis=1)
        scores = raw[np.arange(len(raw)), 4 + categories]
        passed = (scores > self.confidence) & np.isfinite(raw).all(axis=1)
        xywh, scores, categories = raw[passed, :4], scores[passed], categories[passed]
        half_size = xywh[:, 2:] * 0.5
        corners = np.concatenate((xywh[:, :2] - half_size, xywh[:, :2] + half_size), axis=1)
        detections = []
        for selected in class_aware_nms(corners, scores, categories):
            score, index = scores[selected], int(categories[selected])
            x1, y1, x2, y2 = corners[selected]
            x1, x2 = np.clip((np.array([x1, x2]) - left) / scale, 0, width)
            y1, y2 = np.clip((np.array([y1, y2]) - top) / scale, 0, height)
            if x2 <= x1 or y2 <= y1:
                continue
            name = self.names[index]
            detections.append({
                "class_id": index, "class_name": name["name"], "label_zh": name["label_zh"],
                "confidence": round(float(score), 5),
                "box_xyxy": [round(float(value), 2) for value in (x1, y1, x2, y2)],
            })
        return detections


def class_aware_nms(boxes, scores, categories):
    order = np.argsort(-scores, kind="stable")
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    kept = []
    while len(order) and len(kept) < 50:
        best, remaining = order[0], order[1:]
        kept.append(best)
        upper_left = np.maximum(boxes[best, :2], boxes[remaining, :2])
        lower_right = np.minimum(boxes[best, 2:], boxes[remaining, 2:])
        intersections = np.maximum(lower_right - upper_left, 0).prod(axis=1)
        union = areas[best] + areas[remaining] - intersections
        overlap = intersections / np.maximum(union, 1e-7)
        order = remaining[(categories[remaining] != categories[best]) | (overlap <= 0.5)]
    return kept


def frame_record(detections, frame=None, fps=None):
    row = {"counts": dict(Counter(obj["label_zh"] for obj in detections)),
           "detections": detections}
    if frame is not None:
        row["frame"] = frame
        row["time_seconds"] = round(frame / fps, 3)
    return row


def paint(frame, detections, labels):
    output = frame.copy()
    height, width = output.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for obj in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in obj["box_xyxy"])
        color = COLORS[obj["class_id"] % len(COLORS)]
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
    marked = []
    for obj in detections:
        x, y, _, bottom = (int(round(value)) for value in obj["box_xyxy"])
        code = obj["class_id"]
        color = COLORS[code % len(COLORS)]
        caption = f'{labels[code]["display"]} {obj["confidence"]:.2f}'
        (label_w, label_h), baseline = cv2.getTextSize(caption, font, 0.42, 1)
        left = min(max(0, x), max(0, width - label_w - 7))
        label_height = label_h + baseline + 5
        for proposed in (y - label_height, bottom, y, y - 2*label_height):
            top = min(max(0, proposed), max(0, height - label_height))
            right = min(width, left + label_w + 7)
            label_bottom = top + label_height
            if not any(left < r and right > l and top < b and label_bottom > t for l,t,r,b in marked):
                break
        marked.append((left, top, right, label_bottom))
        cv2.rectangle(output, (left, top), (right, label_bottom), color, -1)
        cv2.putText(output, caption, (left + 3, top + label_h + 2), font, 0.42,
                    (17, 29, 40), 1, cv2.LINE_AA)
    return output


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def output_folder(base, stem):
    base.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=f"{stem}_{datetime.now():%Y%m%d_%H%M%S}_", dir=base))


def open_preview(frame, enlarge=False):
    cv2.namedWindow(PREVIEW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    height, width = frame.shape[:2]
    scale = min(1100 / width, 700 / height, 2 if enlarge else 1)
    cv2.resizeWindow(PREVIEW, max(1, round(width * scale)), max(1, round(height * scale)))


def close_preview():
    key = cv2.waitKey(1) & 0xFF
    return key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(PREVIEW, cv2.WND_PROP_VISIBLE) < 1


def image_inference(detector, source, base, preview):
    frame = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"无法读取图片：{source}")
    detections = detector.predict(frame)
    drawn = paint(frame, detections, detector.names)
    folder = output_folder(base, source.stem)
    ok, encoded = cv2.imencode(".jpg", drawn)
    if not ok:
        raise OSError("无法编码标注图片。")
    (folder / "标注图片.jpg").write_bytes(encoded.tobytes())
    write_json(folder / "检测结果.json", {"source": source.name, **frame_record(detections)})
    print(f"检测到 {len(detections)} 个目标。输出目录  {folder}", flush=True)
    if preview:
        try:
            open_preview(drawn, enlarge=True)
            cv2.imshow(PREVIEW, drawn)
            while not close_preview():
                time.sleep(0.02)
        finally:
            cv2.destroyAllWindows()


def video_inference(detector, source, base, preview):
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        if not capture.isOpened():
            raise OSError(f"无法打开视频：{source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        okay, frame = capture.read()
        if not okay or frame is None:
            raise ValueError("视频中没有可解码的画面。")
        folder = output_folder(base, source.stem)
        output = folder / "标注视频.mp4"
        height, width = frame.shape[:2]
        pad_h, pad_w = height % 2, width % 2
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (width + pad_w, height + pad_h))
        if not writer.isOpened():
            raise OSError(f"无法创建输出视频：{output}")
        reported = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(reported) if math.isfinite(reported) and reported > 0 else 0
        processed = 0
        stopped = False
        print(f"正在处理视频。输出目录  {folder}", flush=True)
        if preview:
            open_preview(frame)
        with (folder / "逐帧检测.jsonl").open("w", encoding="utf-8") as trace:
            while okay:
                detections = detector.predict(frame)
                drawn = paint(frame, detections, detector.names)
                if pad_h or pad_w:
                    drawn = cv2.copyMakeBorder(drawn, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
                writer.write(drawn)
                trace.write(json.dumps(frame_record(detections, processed, fps), ensure_ascii=False) + "\n")
                processed += 1
                if processed % 60 == 0:
                    trace.flush()
                    print(f"已处理 {processed}" + (f" / {total} 帧" if total else " 帧"), flush=True)
                if preview:
                    cv2.imshow(PREVIEW, drawn)
                    if close_preview():
                        stopped = True
                        break
                okay, frame = capture.read()
        complete = not stopped and (not total or processed >= total)
        write_json(folder / "视频信息.json", {
            "source": source.name, "fps": fps, "processed_frames": processed,
            "reported_input_frames": total or None, "completed": complete,
        })
        print(f"已输出 {processed} 帧。" if complete else f"已保留处理完成的 {processed} 帧。", flush=True)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()


def webcam(detector, index, limit=0, preview=True):
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    if not capture.isOpened() and sys.platform == "win32":
        capture.release()
        capture = cv2.VideoCapture(index)
    clock = time.perf_counter()
    count = 0
    try:
        if not capture.isOpened():
            raise OSError(f"无法打开摄像头 {index}，请检查系统相机访问权限或尝试其他编号。")
        while not limit or count < limit:
            okay, frame = capture.read()
            if not okay or frame is None:
                raise OSError(f"摄像头 {index} 没有返回画面。")
            detections = detector.predict(frame)
            count += 1
            if preview:
                if count == 1:
                    open_preview(frame)
                drawn = paint(frame, detections, detector.names)
                fps = count / max(time.perf_counter() - clock, 0.001)
                cv2.putText(drawn, f"{fps:.1f} FPS", (9, 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (240, 240, 240), 2, cv2.LINE_AA)
                cv2.imshow(PREVIEW, drawn)
                if close_preview():
                    break
    finally:
        capture.release()
        if preview:
            cv2.destroyAllWindows()
    print(f"摄像头 {index} 已处理 {count} 帧。")


def choose_file():
    import tkinter as tk
    from tkinter import filedialog

    for runtime_tcl in (ROOT / "runtime" / "tcl", ROOT.parent / "runtime" / "tcl"):
        if runtime_tcl.is_dir():
            os.environ.setdefault("TCL_LIBRARY", str(runtime_tcl / "tcl8.6"))
            os.environ.setdefault("TK_LIBRARY", str(runtime_tcl / "tk8.6"))
            break
    root = tk.Tk()
    root.withdraw()
    try:
        path = filedialog.askopenfilename(
            parent=root, title="选择要检测的图片或视频",
            filetypes=[("图片或视频", " ".join(f"*{ext}" for ext in sorted(IMAGE_EXT | VIDEO_EXT))),
                       ("所有文件", "*.*")],
        )
    finally:
        root.destroy()
    return Path(path) if path else None


def main():
    parser = argparse.ArgumentParser(description="菜品目标检测，支持图片、视频和摄像头。")
    parser.add_argument("source", nargs="?", type=Path, help="图片或视频路径")
    parser.add_argument("--model", type=Path, default=None, help="自定义 ONNX 模型路径")
    parser.add_argument("--demo", action="store_true", help="检测随包示例图片")
    parser.add_argument("--camera", type=int, help="摄像头编号，通常为 0")
    parser.add_argument("--conf", type=float, default=0.25, help="检测置信度，默认 0.25")
    parser.add_argument("--output", type=Path, default=ROOT / "检测结果", help="输出目录")
    parser.add_argument("--preview", action="store_true", help="显示图片或视频检测窗口")
    parser.add_argument("--frames", type=int, default=0, help="摄像头最多处理的帧数")
    parser.add_argument("--headless", action="store_true", help="摄像头仅推理，适用于测试")
    args = parser.parse_args()
    if sum((args.source is not None, args.demo, args.camera is not None)) > 1:
        parser.error("请只指定一个输入。")
    if not 0 <= args.conf <= 1 or args.frames < 0 or (args.camera is not None and args.camera < 0):
        parser.error("置信度须为 0 至 1，摄像头编号和帧数须为非负整数。")
    if args.camera is not None:
        webcam(Detector(args.conf, args.model), args.camera, args.frames, preview=not args.headless)
        return
    source = args.source
    if args.demo:
        source = ROOT / "示例" / "餐盘.jpg"
    elif source is None:
        source = choose_file()
    if source is None:
        return
    source = source.expanduser().resolve(strict=True)
    handler = image_inference if source.suffix.lower() in IMAGE_EXT else video_inference
    if source.suffix.lower() not in IMAGE_EXT | VIDEO_EXT:
        parser.error(f"不支持的文件格式：{source.suffix}")
    handler(Detector(args.conf, args.model), source, args.output.resolve(), args.preview)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"检测失败  {exc}", file=sys.stderr)
        raise SystemExit(1) from None
