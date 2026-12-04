"""Train improved YOLO26n food detector (v2) with Copy-Paste dataset, 512 resolution,
mirror/rotation augmentations, and evaluate exported ONNX end-to-end on the 8 test trays.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
import onnxruntime as ort


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA_YAML = PROJECT / "datasets_v2" / "detection_31" / "data.yaml"
CLASSES_JSON = ROOT / "model" / "classes.json"
BASE_WEIGHTS = ROOT / "model" / "yolo26n.pt"
RUNS = PROJECT / "runs_v2"


def imread_u(path: Path) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)


def class_aware_nms(boxes: np.ndarray, scores: np.ndarray, categories: np.ndarray, iou_thr: float = 0.5) -> list[int]:
    order = np.argsort(-scores, kind="stable")
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    kept = []
    while len(order) and len(kept) < 50:
        best, remaining = order[0], order[1:]
        kept.append(int(best))
        ul = np.maximum(boxes[best, :2], boxes[remaining, :2])
        lr = np.minimum(boxes[best, 2:], boxes[remaining, 2:])
        inter = np.maximum(lr - ul, 0).prod(axis=1)
        union = areas[best] + areas[remaining] - inter
        ov = inter / np.maximum(union, 1e-7)
        order = remaining[(categories[remaining] != categories[best]) | (ov <= iou_thr)]
    return kept


def iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-9)


def evaluate_onnx(onnx_path: Path, test_img_dir: Path, test_lbl_dir: Path, imgsz: int = 512, conf: float = 0.25) -> dict:
    classes = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
    names = [c["name"] for c in classes]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    tp_total, fp_total, fn_total = 0, 0, 0
    exact_imgs = 0
    per_image = []
    cls_stats = {n: {"tp": 0, "fp": 0, "fn": 0} for n in names}

    for img_path in sorted(test_img_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        frame = imread_u(img_path)
        h, w = frame.shape[:2]
        scale = min(imgsz / w, imgsz / h)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        pad_w, pad_h = (imgsz - rw) % 32, (imgsz - rh) % 32
        left, top = round(pad_w / 2 - 0.1), round(pad_h / 2 - 0.1)
        resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0

        out = sess.run(None, {in_name: tensor[None]})[0]
        raw = out[0].T
        cats = raw[:, 4:].argmax(axis=1)
        scores = raw[np.arange(len(raw)), 4 + cats]
        keep = (scores > conf) & np.isfinite(raw).all(axis=1)
        xywh, scores, cats = raw[keep, :4], scores[keep], cats[keep]
        half = xywh[:, 2:] * 0.5
        corners = np.concatenate((xywh[:, :2] - half, xywh[:, :2] + half), axis=1)

        preds = []
        for idx in class_aware_nms(corners, scores, cats):
            c = int(cats[idx])
            x1, y1, x2, y2 = corners[idx]
            x1, x2 = np.clip((np.array([x1, x2]) - left) / scale, 0, w)
            y1, y2 = np.clip((np.array([y1, y2]) - top) / scale, 0, h)
            if x2 > x1 and y2 > y1:
                preds.append({"class_name": names[c], "confidence": float(scores[idx]), "box_xyxy": [float(x1), float(y1), float(x2), float(y2)]})

        gts = []
        lbl_path = test_lbl_dir / f"{img_path.stem}.txt"
        for line in lbl_path.read_text(encoding="ascii").splitlines():
            cid, xc, yc, bw, bh = [float(v) for v in line.split()]
            cname = names[int(cid)]
            gts.append((cname, [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]))

        matched = set()
        tp, fp = 0, 0
        for pr in sorted(preds, key=lambda x: -x["confidence"]):
            best_i, best_gi = 0.0, -1
            for gi, (gc, gb) in enumerate(gts):
                if gi in matched or gc != pr["class_name"]:
                    continue
                ov = iou_xyxy(pr["box_xyxy"], gb)
                if ov > best_i:
                    best_i, best_gi = ov, gi
            if best_i >= 0.5:
                matched.add(best_gi)
                tp += 1
                cls_stats[pr["class_name"]]["tp"] += 1
            else:
                fp += 1
                cls_stats[pr["class_name"]]["fp"] += 1
        fn = len(gts) - len(matched)
        for gi, (gc, _) in enumerate(gts):
            if gi not in matched:
                cls_stats[gc]["fn"] += 1

        tp_total += tp
        fp_total += fp
        fn_total += fn
        gt_c = Counter(gc for gc, _ in gts)
        pr_c = Counter(p["class_name"] for p in preds)
        exact = gt_c == pr_c
        exact_imgs += int(exact)
        per_image.append({
            "image": img_path.name,
            "tp": tp, "fp": fp, "fn": fn,
            "count_exact": exact,
            "missed": [gts[i][0] for i in range(len(gts)) if i not in matched],
            "extra": [p["class_name"] for p in preds if p["class_name"] not in gt_c],
        })

    prec = tp_total / max(tp_total + fp_total, 1)
    rec = tp_total / max(tp_total + fn_total, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "onnx": str(onnx_path),
        "imgsz": imgsz,
        "conf": conf,
        "tp": tp_total, "fp": fp_total, "fn": fn_total,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "exact_count_images": f"{exact_imgs}/{len(per_image)}",
        "per_image": per_image,
        "zero_recall_classes": sorted(k for k, v in cls_stats.items() if v["fn"] > 0 and v["tp"] == 0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_YAML)
    parser.add_argument("--weights", type=Path, default=BASE_WEIGHTS)
    parser.add_argument("--name", default="det_v2_512")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--eval-only", type=Path)
    args = parser.parse_args()

    test_img_dir = args.data.parent / "images" / "test"
    test_lbl_dir = args.data.parent / "labels" / "test"

    if args.eval_only:
        res = evaluate_onnx(args.eval_only, test_img_dir, test_lbl_dir, imgsz=args.imgsz)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".cache" / "ultralytics")
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache" / "matplotlib")
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    print("Training YOLO26n-det v2 on:", torch.cuda.get_device_name(0) if device == 0 else "CPU")
    model = YOLO(str(args.weights.resolve()), task="detect")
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
        max_det=50,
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
    # PyTorch test eval
    pt_model = YOLO(str(best_pt), task="detect")
    pt_metrics = pt_model.val(data=str(args.data.resolve()), split="test", imgsz=args.imgsz, device=device, plots=False)

    # Export dynamic ONNX compatible with infer.py
    with TemporaryDirectory(prefix="det_export_") as tmp:
        snap = shutil.copy2(best_pt, Path(tmp) / "best.pt")
        ex_model = YOLO(str(snap), task="detect")
        exported = ex_model.export(format="onnx", imgsz=args.imgsz, dynamic=True, opset=17, simplify=False, batch=1, device="cpu")
        out_onnx = run_dir / "food_yolo26n_v2.onnx"
        shutil.copy2(exported, out_onnx)

    onnx_eval = evaluate_onnx(out_onnx, test_img_dir, test_lbl_dir, imgsz=args.imgsz, conf=0.25)
    report = {
        "best_pt": str(best_pt),
        "pytorch_test_metrics": {k: float(v) for k, v in pt_metrics.results_dict.items()},
        "onnx_test_eval": onnx_eval,
    }
    (run_dir / "test_eval_v2.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
