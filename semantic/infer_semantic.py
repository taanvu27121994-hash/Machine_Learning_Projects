"""Offline CPU semantic segmentation for images, video files, and webcams."""
from __future__ import annotations

import argparse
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
MODEL_V2 = ROOT.parent / "runs_v2" / "sem_v2_512" / "food_yolo26n_sem_v2_uint8.onnx"
MODEL_V1 = ROOT / "model" / "food_yolo26n_sem.onnx"
CLASSES_34 = ROOT.parent / "datasets_v2" / "semantic_34" / "classes.json"
CLASSES_32 = ROOT / "model" / "classes.json"
IMAGE_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_FORMATS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".mpeg", ".mpg"}
TITLE = "Food semantic segmentation  |  Q / Esc"
MAX_SIDE = 512
STRIDE = 32


def _default_model_and_classes(model, classes):
    if model is None:
        model = MODEL_V2 if MODEL_V2.is_file() else MODEL_V1
    if classes is None:
        if Path(model).name.startswith("food_yolo26n_sem_v2") and CLASSES_34.is_file():
            classes = CLASSES_34
        else:
            classes = CLASSES_32
    return Path(model), Path(classes)


class Segmenter:
    def __init__(self, model=None, classes=None):
        model, classes = _default_model_and_classes(model, classes)
        self.classes = json.loads(classes.read_text(encoding="utf-8"))
        if [item["id"] for item in self.classes] != list(range(len(self.classes))) or self.classes[0]["name"] != "background":
            raise ValueError("类别表必须从背景 0 开始，且编号连续。")
        self.colors = np.asarray([item["color_rgb"][::-1] for item in self.classes], dtype=np.uint8)
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = max(1, min(os.cpu_count() or 1, 4))
        self.session = ort.InferenceSession(str(model), sess_options=settings, providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or len(inputs[0].shape) != 4 or inputs[0].shape[1] != 3:
            raise ValueError("ONNX 模型输入应为 RGB 图像张量。")
        self.input_name = inputs[0].name

    def predict(self, frame):
        height, width = frame.shape[:2]
        ratio = min(MAX_SIDE / height, MAX_SIDE / width)
        scaled_width = max(1, round(width * ratio))
        scaled_height = max(1, round(height * ratio))
        pad_x = (MAX_SIDE - scaled_width) % STRIDE
        pad_y = (MAX_SIDE - scaled_height) % STRIDE
        left, top = round(pad_x / 2 - 0.1), round(pad_y / 2 - 0.1)
        resized = cv2.resize(frame, (scaled_width, scaled_height), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(resized, top, pad_y-top, left, pad_x-left,
                                    cv2.BORDER_CONSTANT, value=(114,114,114))
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
        chw /= 255.0
        result = self.session.run(None, {self.input_name: chw[None]})[0]
        if result.ndim != 3 or result.shape != (1, *padded.shape[:2]):
            raise ValueError(f"ONNX 模型输出不是像素类别图：{result.shape}")
        labels = result[0, top:top+scaled_height, left:left+scaled_width]
        if labels.dtype != np.uint8 or int(labels.max()) >= len(self.classes):
            raise ValueError("ONNX 模型输出含无效类别。")
        return cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)

    def regions(self, mask):
        ids, counts = np.unique(mask, return_counts=True)
        regions = []
        for class_id, pixels in zip(ids, counts):
            if not class_id:
                continue
            category = self.classes[int(class_id)]
            regions.append({
                "class_id": int(class_id), "class_name": category["name"],
                "label_zh": category["label_zh"], "pixels": int(pixels),
                "image_ratio": round(int(pixels) / mask.size, 6),
            })
        return sorted(regions, key=lambda row: row["pixels"], reverse=True)

    def render(self, frame, mask, regions):
        colors = self.colors[mask]
        foreground = mask != 0
        pane = frame.copy()
        overlay = cv2.addWeighted(frame, 0.49, colors, 0.51, 0)
        pane[foreground] = overlay[foreground]
        height, width = pane.shape[:2]
        panel_w = max(194, min(300, width//3))
        panel = np.full((height, panel_w, 3), (27,24,21), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        size = min(0.56, max(0.42, height / 620))
        spacing = 24 if height >= 300 else 20
        header, first_y = min(24, max(4, height//3)), 43
        cv2.putText(panel, "Food regions", (10,header), font, size, (241,246,249), 1, cv2.LINE_AA)
        if not regions and height > 54:
            cv2.putText(panel, "No food regions", (10,51), font, size, (164,180,190), 1, cv2.LINE_AA)
        max_rows = max(0, (height - first_y - 8) // spacing + 1)
        visible = min(max_rows - 1, len(regions)) if len(regions) > max_rows else len(regions)
        for index, item in enumerate(regions[:max(0, visible)]):
            y = first_y + index * spacing
            class_id = item["class_id"]
            cv2.rectangle(panel, (11, y-8), (22, y+2), tuple(map(int,self.colors[class_id])), -1)
            display = self.classes[class_id]["display"]
            cv2.putText(panel, display, (31,y+1), font, size, (227,237,244), 1, cv2.LINE_AA)
        if visible < len(regions) and max_rows:
            y = first_y + max(visible,0) * spacing
            cv2.putText(panel, f"+ {len(regions) - max(visible,0)} more", (11,y+1),
                        font, size, (164,180,190), 1, cv2.LINE_AA)
        return np.concatenate((pane, panel), axis=1)


def image_read(path):
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图片 {path}")
    return img


def image_write(path, image):
    okay, data = cv2.imencode(path.suffix, image)
    if not okay:
        raise OSError(f"无法编码图像 {path.name}")
    path.write_bytes(data.tobytes())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def folder_for(parent, name):
    parent.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix=f"{name}_{datetime.now():%Y%m%d_%H%M%S}_", dir=parent))


def show_window(frame, enlarge=False):
    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    height, width = frame.shape[:2]
    ratio = min(1100 / width, 720 / height, 1.75 if enlarge else 1)
    cv2.resizeWindow(TITLE, max(1, round(width*ratio)), max(1, round(height*ratio)))


def preview_closed():
    key = cv2.waitKey(1) & 0xFF
    return key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1


def process_image(model, source, output, preview):
    frame = image_read(source)
    mask = model.predict(frame)
    areas = model.regions(mask)
    rendered = model.render(frame, mask, areas)
    target = folder_for(output, source.stem)
    image_write(target / "分割叠图.jpg", rendered)
    image_write(target / "像素类别图.png", mask)
    write_json(target / "区域统计.json", {"image": source.name, "regions": areas})
    print(f"已识别 {len(areas)} 类菜品区域。输出目录  {target}", flush=True)
    if preview:
        try:
            show_window(rendered, enlarge=True)
            cv2.imshow(TITLE, rendered)
            while not preview_closed():
                time.sleep(0.02)
        finally:
            cv2.destroyAllWindows()


def media_frames(capture, max_frames=0):
    count = 0
    while not max_frames or count < max_frames:
        okay, frame = capture.read()
        if not okay or frame is None:
            break
        yield count, frame
        count += 1


def process_video(model, source, output, preview):
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        if not capture.isOpened():
            raise OSError(f"无法打开视频 {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        target = folder_for(output, source.stem)
        count = 0
        stopped = False
        print(f"正在分割视频。输出目录  {target}", flush=True)
        with (target / "逐帧区域.jsonl").open("w", encoding="utf-8") as trace:
            for index, frame in media_frames(capture):
                mask = model.predict(frame)
                areas = model.regions(mask)
                annotated = model.render(frame, mask, areas)
                height, width = annotated.shape[:2]
                if (height % 2) or (width % 2):
                    annotated = cv2.copyMakeBorder(annotated, 0, height%2, 0, width%2, cv2.BORDER_REPLICATE)
                if writer is None:
                    writer = cv2.VideoWriter(str(target / "分割视频.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (annotated.shape[1], annotated.shape[0]))
                    if not writer.isOpened():
                        raise OSError("无法创建分割视频。")
                    if preview:
                        show_window(annotated)
                writer.write(annotated)
                trace.write(json.dumps({"frame": index, "time_seconds": round(index/fps,3),
                                        "regions": areas}, ensure_ascii=False) + "\n")
                count += 1
                if count % 60 == 0:
                    trace.flush()
                    print(f"已处理 {count} 帧", flush=True)
                if preview:
                    cv2.imshow(TITLE, annotated)
                    if preview_closed():
                        stopped = True
                        break
        if not count:
            raise ValueError("视频没有能解码的画面。")
        reported = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        completed = not stopped and (not math.isfinite(reported) or count >= reported)
        write_json(target / "视频信息.json", {"source": source.name, "frames": count, "fps": fps,
                                             "completed": completed})
        print(f"已输出 {count} 帧。", flush=True)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()


def process_camera(model, index, frames, preview):
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    if not capture.isOpened() and sys.platform == "win32":
        capture.release()
        capture = cv2.VideoCapture(index)
    processed = 0
    try:
        if not capture.isOpened():
            raise OSError(f"无法打开摄像头 {index}。")
        for number, frame in media_frames(capture,frames):
            mask = model.predict(frame)
            processed = number + 1
            if preview:
                annotated = model.render(frame, mask, model.regions(mask))
                if not number:
                    show_window(annotated)
                cv2.imshow(TITLE, annotated)
                if preview_closed():
                    break
        if not processed:
            raise OSError(f"摄像头 {index} 未提供可解码画面。")
        print(f"摄像头 {index} 已分割 {processed} 帧。")
    finally:
        capture.release()
        if preview:
            cv2.destroyAllWindows()


def pick_media():
    import tkinter as tk
    from tkinter import filedialog

    for tcl in (ROOT / "runtime" / "tcl", ROOT.parent / "runtime" / "tcl"):
        if tcl.is_dir():
            os.environ.setdefault("TCL_LIBRARY", str(tcl / "tcl8.6"))
            os.environ.setdefault("TK_LIBRARY", str(tcl / "tk8.6"))
            break
    window = tk.Tk()
    window.withdraw()
    try:
        selected = filedialog.askopenfilename(
            parent=window, title="选择要做语义分割的图片或视频",
            filetypes=[("图片或视频", " ".join(f"*{ext}" for ext in sorted(IMAGE_FORMATS | VIDEO_FORMATS))),
                       ("所有文件", "*.*")],
        )
    finally:
        window.destroy()
    return Path(selected) if selected else None


def main():
    parser = argparse.ArgumentParser(description="菜品语义分割。支持图片、视频及摄像头。")
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--classes", type=Path, default=None)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--camera", type=int)
    parser.add_argument("--output", type=Path, default=ROOT / "分割结果")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if sum((args.source is not None, args.demo, args.camera is not None)) > 1:
        parser.error("请只指定一种输入。")
    if args.frames < 0 or (args.camera is not None and args.camera < 0):
        parser.error("帧数和摄像头编号须为非负整数。")
    if args.camera is not None:
        process_camera(Segmenter(args.model, args.classes), args.camera, args.frames, preview=not args.headless)
        return
    source = ROOT / "示例" / "餐盘.jpg" if args.demo else args.source or pick_media()
    if source is None:
        return
    source = source.expanduser().resolve(strict=True)
    suffix = source.suffix.lower()
    if suffix not in IMAGE_FORMATS | VIDEO_FORMATS:
        parser.error(f"不支持的媒体格式 {source.suffix}")
    handler = process_image if suffix in IMAGE_FORMATS else process_video
    handler(Segmenter(args.model, args.classes), source, args.output.resolve(), args.preview)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"分割失败  {exc}", file=sys.stderr)
        raise SystemExit(1) from None
