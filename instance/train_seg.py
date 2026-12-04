"""Train YOLO26n-seg instance segmentation (zero extra annotation cost from yTrain masks).
Solves roastlamb/gravy overlap and multi-instance food counting (e.g. 2 tomatoes, multiple zucchini slices).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA_YAML = PROJECT / "datasets_v2" / "instance_seg_31" / "data.yaml"
SEM_TEST_MASKS = PROJECT / "datasets_v2" / "semantic_34" / "masks" / "test"
SEM_CLASSES = PROJECT / "datasets_v2" / "semantic_34" / "classes.json"
RUNS = PROJECT / "runs_v2"


def evaluate_instance_as_semantic_and_det(pt_path: Path, data_yaml: Path, imgsz: int = 512, conf: float = 0.25) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(pt_path), task="segment")
    val_res = model.val(data=str(data_yaml), split="test", imgsz=imgsz, device="cpu", plots=False)

    classes = json.loads(SEM_CLASSES.read_text(encoding="utf-8"))
    food_names = [c["name"] for c in classes[1:32]]
    test_img_dir = data_yaml.parent / "images" / "test"

    # Also compute pixel mIoU (classes 1..31 vs background) for comparison with semantic models
    nc = 32
    confusion = np.zeros((nc, nc), dtype=np.int64)
    per_img = []
    for img_path in sorted(test_img_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        frame = cv2.imdecode(np.frombuffer(img_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = frame.shape[:2]
        res = model.predict(frame, imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]
        pred_sem = np.zeros((h, w), dtype=np.uint8)
        if res.masks is not None and res.boxes is not None:
            masks_np = res.masks.data.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().int().numpy()
            # Paint lower-confidence masks first so higher-confidence instances win on pixel overlap
            for idx in np.argsort(confs):
                m = cv2.resize(masks_np[idx], (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
                pred_sem[m] = int(clss[idx]) + 1

        gt_raw = cv2.imdecode(np.frombuffer((SEM_TEST_MASKS / f"{img_path.stem}.png").read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        # Collapse tray(32)/cutlery(33) -> 0 for food mIoU apples-to-apples comparison
        gt_food = np.where((gt_raw >= 1) & (gt_raw <= 31), gt_raw, 0)
        bins = gt_food.astype(np.int64).ravel() * nc + pred_sem.astype(np.int64).ravel()
        tally = np.bincount(bins, minlength=nc * nc).reshape((nc, nc))
        confusion += tally
        per_img.append({"image": img_path.name, "instances": int(len(res.boxes)) if res.boxes is not None else 0})

    tp = np.diag(confusion)
    true_cnt = confusion.sum(axis=1)
    union = true_cnt + confusion.sum(axis=0) - tp
    iou = np.divide(tp, union, where=union > 0, out=np.zeros_like(tp, dtype=float))
    present = true_cnt > 0
    food_present = present.copy()
    food_present[0] = False
    return {
        "best_pt": str(pt_path),
        "box_and_mask_test_metrics": {k: float(v) for k, v in val_res.results_dict.items()},
        "food_mean_iou_30": float(iou[food_present].mean()),
        "per_class_food_iou": {food_names[i - 1]: (round(float(iou[i]), 4) if present[i] else None) for i in range(1, 32)},
        "images": per_img,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_YAML)
    parser.add_argument("--weights", type=Path, default=ROOT / "model" / "yolo26n-seg.pt")
    parser.add_argument("--name", default="inst_seg_512")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=512)
    args = parser.parse_args()

    os.environ["YOLO_OFFLINE"] = "false"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(PROJECT / "detection" / ".cache" / "ultralytics")
    os.environ["MPLCONFIGDIR"] = str(PROJECT / "detection" / ".cache" / "matplotlib")
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    w_arg = str(args.weights.resolve()) if args.weights.is_file() else "yolo26n-seg.pt"
    print("Training YOLO26n-seg on:", torch.cuda.get_device_name(0) if device == 0 else "CPU")
    model = YOLO(w_arg, task="segment")
    model.train(
        data=str(args.data.resolve()),
        project=str(RUNS),
        name=args.name,
        device=device,
        epochs=args.epochs,
        imgsz=args.imgsz,
        rect=True,
        batch=args.batch,
        workers=0,
        amp=(device == 0),
        cache=False,
        pretrained=True,
        optimizer="auto",
        patience=20,
        seed=42,
        deterministic=False,
        overlap_mask=False,  # Crucial: allows roastlamb & gravy overlapping masks independently
        mosaic=0.0,
        mixup=0.0,
        cutmix=0.0,
        close_mosaic=0,
        degrees=25.0,
        fliplr=0.5,
        flipud=0.3,
        translate=0.06,
        scale=0.18,
        hsv_h=0.015,
        hsv_s=0.18,
        hsv_v=0.22,
        plots=False,
        val=True,
        exist_ok=True,
    )

    best_pt = Path(model.trainer.best)
    run_dir = best_pt.parent.parent
    with TemporaryDirectory(prefix="seg_export_") as tmp:
        snap = shutil.copy2(best_pt, Path(tmp) / "best.pt")
        ex_model = YOLO(str(snap), task="segment")
        exported = ex_model.export(format="onnx", imgsz=args.imgsz, dynamic=True, opset=17, simplify=False, batch=1, device="cpu")
        shutil.copy2(exported, run_dir / "food_yolo26n_seg.onnx")

    report = evaluate_instance_as_semantic_and_det(best_pt, args.data, imgsz=args.imgsz)
    (run_dir / "test_eval_seg.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
