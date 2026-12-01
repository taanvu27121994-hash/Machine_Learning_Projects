"""Train, evaluate, and run the food detector from the shared food dataset."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import time


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
ANNOTATIONS = PROJECT / "training_data" / "detection_labels.json"
ORIGINAL_TRAIN = PROJECT / "06-食物分割-训练集"
ORIGINAL_TEST = PROJECT / "06-食物分割-测试集"
BASE_WEIGHTS = ROOT / "model" / "yolo26n.pt"
DATA = ROOT / "dataset"
RUNS = ROOT / "runs"
RUN_NAME = "food_yolo26n"
BEST = ROOT / "model" / "best.pt"
SPLITS = ("train", "val", "test")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(original_train, original_test):
    annotation_bytes = ANNOTATIONS.read_bytes()
    annotation_hash = sha256(annotation_bytes).hexdigest()
    data_yaml = DATA / "data.yaml"
    if DATA.exists():
        manifest_path = DATA / "manifest.json"
        if not (manifest_path.is_file() and data_yaml.is_file()):
            raise ValueError(f"Incomplete detection dataset at {DATA}. Rename it before preparing again.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("annotations_sha256") != annotation_hash:
            raise ValueError(f"Annotations changed. Rename {DATA} before preparing again.")
        return data_yaml

    annotations = json.loads(annotation_bytes)
    names = annotations["class_names"]
    sources = {"train": original_train / "XTrain", "val": original_train / "XTrain",
               "test": original_test / "XTest"}
    with TemporaryDirectory(prefix="food-dataset-", dir=ROOT) as temp:
        staging = Path(temp) / "dataset"
        manifest = {"annotations_sha256": annotation_hash, "splits": {}, "class_names": names}
        for split in SPLITS:
            images = staging / "images" / split
            labels = staging / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            counts = Counter()
            rows = annotations["splits"][split]
            for filename, record in rows.items():
                if Path(filename).name != filename:
                    raise ValueError(f"Invalid dataset filename: {filename}")
                source = sources[split] / filename
                image_bytes = source.read_bytes()
                if sha256(image_bytes).hexdigest() != record["sha256"]:
                    raise ValueError(f"Original image bytes do not match the annotations: {source}")
                (images / filename).write_bytes(image_bytes)
                lines = record["labels"]
                for line in lines:
                    counts[names[int(line.split()[0])]] += 1
                (labels / f"{Path(filename).stem}.txt").write_bytes(
                    "".join(line + "\n" for line in lines).encode("ascii")
                )
            manifest["splits"][split] = {"images": len(rows), "boxes": counts.total(), "class_counts": counts}
            print(f"{split}: {len(rows)} images, {counts.total()} boxes")
        write_json(staging / "manifest.json", manifest)
        write_json(staging / "data.yaml", {**{split: f"images/{split}" for split in SPLITS}, "names": names})
        staging.rename(DATA)
    return data_yaml


def runtime(device):
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".cache" / "ultralytics")
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")

    import torch
    from ultralytics import YOLO

    if device == "auto":
        device = 0 if torch.cuda.is_available() else "cpu"
    if isinstance(device, int):
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    return YOLO, device


def train(args):
    data = prepare(args.original_train, args.original_test)
    weights = Path(args.weights).resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Local pretrained checkpoint: {weights}")
    YOLO, device = runtime(args.device)
    expected_run = RUNS / args.name
    if expected_run.exists():
        raise FileExistsError(f"Training run already exists: {expected_run}. Choose a new --name.")
    model = YOLO(str(weights), task="detect")
    model.train(
        data=str(data), project=str(RUNS), name=args.name, device=device,
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, workers=0,
        amp=device != "cpu", cache="ram", pretrained=True, optimizer="auto",
        patience=20, seed=42, deterministic=False, save=True, save_period=-1,
        plots=False, val=True, exist_ok=False, max_det=50, close_mosaic=0,
        degrees=0, fliplr=0, flipud=0, mosaic=0, mixup=0, cutmix=0,
        translate=0.04, scale=0.08, hsv_h=0.01, hsv_s=0.12, hsv_v=0.18,
    )
    checkpoint = Path(model.trainer.best)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Best checkpoint missing: {checkpoint}")
    print(f"Best checkpoint: {checkpoint}")


def open_model(args):
    weights = Path(args.weights).resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Trained weights: {weights}")
    YOLO, device = runtime(args.device)
    model = YOLO(str(weights), task="detect")
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if list(model.names.values()) != manifest["class_names"]:
        raise ValueError("The model class order does not match this dataset.")
    return model, device


def export_onnx(args):
    import shutil

    weights = args.weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Trained weights: {weights}")
    output = args.output.resolve()
    if output.suffix.lower() != ".onnx" or output.exists():
        raise ValueError(f"Choose a new .onnx output file: {output}")
    YOLO, _ = runtime("cpu")
    labels = json.loads((ROOT / "model" / "classes.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix="detector-export-") as temp:
        checkpoint = shutil.copy2(weights, Path(temp) / "detector.pt")
        model = YOLO(checkpoint, task="detect")
        if list(model.names.values()) != [row["name"] for row in labels]:
            raise ValueError("The checkpoint class order does not match model/classes.json.")
        exported = model.export(format="onnx", imgsz=416, dynamic=True, opset=17,
                                simplify=False, quantize=32, nms=None, batch=1, device="cpu")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exported, output)
    print(f"ONNX: {output}")


def evaluate(args):
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    model, device = open_model(args)
    target = RUNS / "test_inference"
    metrics = model.val(
        data=str(DATA / "data.yaml"), split="test", device=device, imgsz=args.imgsz,
        batch=8, workers=0, plots=False, project=str(target), name="metrics", exist_ok=True,
    )
    images = DATA / "images" / "test"
    picture_paths = sorted(path for path in images.iterdir() if path.suffix.lower() in {".jpg", ".jpeg"})
    pictures = target / "annotated"
    pictures.mkdir(parents=True, exist_ok=True)
    rows = []
    for result in model.predict(
        source=[str(path) for path in picture_paths], stream=True, device=device,
        imgsz=args.imgsz, conf=args.conf, max_det=50, save=False, verbose=False,
    ):
        original = Path(result.path)
        gt = Counter(
            manifest["class_names"][int(line.split()[0])]
            for line in (DATA / "labels" / "test" / f"{original.stem}.txt").read_text().splitlines()
        )
        predicted = Counter()
        objects = []
        if result.boxes is not None:
            coords = result.boxes.xyxy.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
            categories = result.boxes.cls.cpu().int().tolist()
            for bbox, score, category in zip(coords, scores, categories):
                name = result.names[category]
                predicted[name] += 1
                objects.append({"class_name": name, "confidence": round(score, 5),
                                "box_xyxy": [round(v, 2) for v in bbox]})
        annotated = pictures / f"{original.stem}.jpg"
        result.save(filename=str(annotated))
        rows.append({"image": original.name, "expected": dict(gt), "predicted": dict(predicted),
                     "all_counts_correct": gt == predicted, "detections": objects})
    if len(rows) != manifest["splits"]["test"]["images"]:
        raise ValueError("Inference did not cover the entire test split.")
    report = {
        "weights": str(Path(args.weights).resolve()), "device": str(device),
        "imgsz": args.imgsz, "confidence_for_annotated_images": args.conf,
        "test_metrics": {name: float(value) for name, value in metrics.results_dict.items()},
        "test_classes_missing_from_annotations": sorted(set(manifest["class_names"]) -
                                                        manifest["splits"]["test"]["class_counts"].keys()),
        "all_counts_correct_images": sum(row["all_counts_correct"] for row in rows),
        "images": rows,
    }
    write_json(target / "测试结果.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "images"}, ensure_ascii=False, indent=2))


def camera(args):
    import cv2

    model, device = open_model(args)
    capture = cv2.VideoCapture(args.index, cv2.CAP_DSHOW) if args.backend == "dshow" else cv2.VideoCapture(args.index)
    count = 0
    elapsed = 0.0
    title = "Food detection - Q or Esc to quit"
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open camera {args.index}. Close other camera apps or try another index.")
        while not args.frames or count < args.frames:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Camera {args.index} did not return a frame.")
            started = time.perf_counter()
            result = model.predict(source=frame, imgsz=args.imgsz, conf=args.conf,
                                   device=device, max_det=50, verbose=False)[0]
            seconds = time.perf_counter() - started
            count += 1
            if count > 1:
                elapsed += seconds
            if not args.headless:
                canvas = result.plot()
                fps = (count - 1) / elapsed if elapsed else 0.0
                cv2.putText(canvas, f"Inference: {fps:.1f} FPS  |  Q / Esc", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.58, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(title, canvas)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        capture.release()
        if not args.headless:
            cv2.destroyAllWindows()
    fps = (count - 1) / elapsed if elapsed else 0.0
    print(f"camera {args.index}: {count} frames, {fps:.1f} inference FPS after warmup")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    prep = modes.add_parser("prepare")
    prep.set_defaults(run=lambda args: print(prepare(args.original_train, args.original_test)))
    training = modes.add_parser("train")
    training.add_argument("--weights", type=Path, default=BASE_WEIGHTS)
    training.add_argument("--name", default=RUN_NAME)
    training.add_argument("--epochs", type=int, default=80)
    training.add_argument("--batch", type=int, default=24)
    training.set_defaults(run=train)
    exporter = modes.add_parser("export")
    exporter.add_argument("--weights", type=Path, default=BEST)
    exporter.add_argument("--output", type=Path, required=True)
    exporter.set_defaults(run=export_onnx)
    testing = modes.add_parser("evaluate")
    testing.set_defaults(run=evaluate)
    webcam = modes.add_parser("camera")
    webcam.add_argument("--index", type=int, default=0)
    webcam.add_argument("--backend", choices=("dshow", "auto"), default="dshow")
    webcam.add_argument("--frames", type=int, default=0)
    webcam.add_argument("--headless", action="store_true")
    webcam.set_defaults(run=camera)
    for mode in (prep, training):
        mode.add_argument("--original-train", type=Path, default=ORIGINAL_TRAIN)
        mode.add_argument("--original-test", type=Path, default=ORIGINAL_TEST)
    for mode in (training, testing, webcam):
        mode.add_argument("--imgsz", type=int, default=416)
        mode.add_argument("--device", choices=("auto", "cpu"), default="auto")
    for mode in (testing, webcam):
        mode.add_argument("--weights", type=Path, default=BEST)
        mode.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    if hasattr(args, "imgsz") and (args.imgsz <= 0 or args.imgsz % 32):
        parser.error("--imgsz must be a positive multiple of 32")
    if hasattr(args, "conf") and not 0 <= args.conf <= 1:
        parser.error("--conf must be in [0, 1]")
    if hasattr(args, "epochs") and (args.epochs < 1 or args.batch < 1):
        parser.error("--epochs and --batch must be positive")
    if hasattr(args, "frames") and (args.frames < 0 or args.index < 0):
        parser.error("--frames and --index must be nonnegative")
    args.run(args)


if __name__ == "__main__":
    main()
