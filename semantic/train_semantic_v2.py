"""Train improved YOLO26n-sem (v2) with:
- 34 classes (0=bg, 1..31=foods, 32=tray, 33=cutlery) + cleaned masks + Copy-Paste augmentation
- Focal Cross-Entropy (gamma=1.5, cls_pw=1.0) + Present-Class Tversky/Dice Loss
- Aligned 512 training & inference scale + flip/rotation/color augmentations
- Exports BOTH standard UINT8 ONNX and Float32 Logits ONNX (for confidence thresholding, TTA, and fusion)
- Evaluates on the 8 official test trays against baseline food_mean_iou (0.5224).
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
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA_YAML = PROJECT / "datasets_v2" / "semantic_34" / "data.yaml"
CLASSES_JSON = PROJECT / "datasets_v2" / "semantic_34" / "classes.json"
BASE_WEIGHTS = ROOT / "model" / "yolo26n-sem.pt"
RUNS = PROJECT / "runs_v2"


def export_logits_onnx(pt_path: Path, out_onnx: Path, imgsz: int = 512) -> None:
    """Export YOLO26n-sem with raw upsampled [B, nc, H, W] float32 logits (no in-graph uint8 argmax)."""
    from ultralytics import YOLO

    with TemporaryDirectory(prefix="sem_logits_export_") as tmp:
        snap = shutil.copy2(pt_path, Path(tmp) / "best.pt")
        yolo = YOLO(str(snap), task="semantic")
        net = yolo.model.cpu().eval()
        head = net.model[-1]
        head.export = True
        head.format = "logits"  # Bypass head.py line 1990 argmax baking; emits [B, nc, H, W] float32 logits

        dummy = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
        with torch.no_grad():
            test_out = net(dummy)
            if isinstance(test_out, (tuple, list)):
                test_out = test_out[0]
            assert test_out.ndim == 4 and test_out.dtype == torch.float32, f"Unexpected logits output: {test_out.shape}, {test_out.dtype}"

        torch.onnx.export(
            net,
            dummy,
            str(out_onnx),
            opset_version=17,
            input_names=["images"],
            output_names=["logits"],
            dynamic_axes={"images": {0: "batch", 2: "height", 3: "width"}, "logits": {0: "batch", 2: "height", 3: "width"}},
            dynamo=False,
        )
        g = onnx.load(str(out_onnx))
        onnx.checker.check_model(g)
        meta = {
            "description": "YOLO26n-sem v2 float32 logits (34 classes incl tray & cutlery)",
            "imgsz": str([imgsz, imgsz]),
            "names": json.dumps(net.names, ensure_ascii=False),
        }
        onnx.helper.set_model_props(g, meta)
        onnx.save(g, str(out_onnx))
    print("Exported float32 logits ONNX:", out_onnx)


def predict_logits_onnx(sess: ort.InferenceSession, in_name: str, frame: np.ndarray, max_side: int = 512, stride: int = 32) -> np.ndarray:
    """Run ONNX logits session on BGR frame and return probability map [C, H, W] aligned to frame."""
    h, w = frame.shape[:2]
    ratio = min(max_side / h, max_side / w)
    sw, sh = max(1, round(w * ratio)), max(1, round(h * ratio))
    pad_x = (max_side - sw) % stride
    pad_y = (max_side - sh) % stride
    left, top = round(pad_x / 2 - 0.1), round(pad_y / 2 - 0.1)
    resized = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, pad_y - top, left, pad_x - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0

    logits = sess.run(None, {in_name: chw[None]})[0][0]  # [C, Hp, Wp]
    logits = logits[:, top:top + sh, left:left + sw]
    # Softmax in float32
    logits = logits - logits.max(axis=0, keepdims=True)
    exp_l = np.exp(logits)
    probs = exp_l / np.maximum(exp_l.sum(axis=0, keepdims=True), 1e-8)
    # Resize channel-wise back to original frame (H, W)
    probs_hwc = cv2.resize(probs.transpose(1, 2, 0), (w, h), interpolation=cv2.INTER_LINEAR)
    return probs_hwc.transpose(2, 0, 1)


def evaluate_logits_onnx(
    onnx_path: Path,
    test_img_dir: Path,
    test_mask_dir: Path,
    classes_json: Path,
    max_side: int = 512,
    prob_threshold: float = 0.0,
    tta: bool = False,
) -> dict:
    classes = json.loads(classes_json.read_text(encoding="utf-8"))
    names = [c["name"] for c in classes]
    nc = len(names)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    # Compute BOTH:
    # 1) Full 34-class confusion matrix (incl tray=32, cutlery=33)
    # 2) Collapsed 32-class food-only confusion matrix (tray/cutlery -> 0) for direct baseline comparison!
    conf_34 = np.zeros((nc, nc), dtype=np.int64)
    conf_food = np.zeros((32, 32), dtype=np.int64)
    per_img = []

    for img_path in sorted(test_img_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        frame = cv2.imdecode(np.frombuffer(img_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        probs = predict_logits_onnx(sess, in_name, frame, max_side=max_side)
        if tta:
            flipped = cv2.flip(frame, 1)
            probs_f = predict_logits_onnx(sess, in_name, flipped, max_side=max_side)[:, :, ::-1]
            probs = 0.5 * (probs + probs_f)

        pred = probs.argmax(axis=0).astype(np.uint8)
        if prob_threshold > 0.0:
            max_p = probs.max(axis=0)
            # Only suppress uncertain food pixels (keep tray/bg predictions intact if thresholded)
            uncertain_food = (max_p < prob_threshold) & (pred >= 1) & (pred <= 31)
            pred[uncertain_food] = 0

        gt = cv2.imdecode(np.frombuffer((test_mask_dir / f"{img_path.stem}.png").read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        valid = gt != 255

        bins34 = gt[valid].astype(np.int64) * nc + pred[valid].astype(np.int64)
        conf_34 += np.bincount(bins34, minlength=nc * nc).reshape((nc, nc))

        gt_f = np.where((gt >= 1) & (gt <= 31), gt, 0)
        pr_f = np.where((pred >= 1) & (pred <= 31), pred, 0)
        bins_f = gt_f[valid].astype(np.int64) * 32 + pr_f[valid].astype(np.int64)
        tally_f = np.bincount(bins_f, minlength=32 * 32).reshape((32, 32))
        conf_food += tally_f

        tp_f = np.diag(tally_f)
        tc_f = tally_f.sum(axis=1)
        u_f = tc_f + tally_f.sum(axis=0) - tp_f
        iou_f = np.divide(tp_f, u_f, where=u_f > 0, out=np.zeros_like(tp_f, dtype=float))
        fp_present = (tc_f > 0)
        fp_present[0] = False
        per_img.append({
            "image": img_path.name,
            "food_mean_iou": round(float(iou_f[fp_present].mean()), 4),
            "pixel_accuracy_34": round(float((gt[valid] == pred[valid]).mean()), 4),
        })

    def summarize(cm, cls_names, food_slice=False):
        tp = np.diag(cm)
        tc = cm.sum(axis=1)
        u = tc + cm.sum(axis=0) - tp
        iou = np.divide(tp, u, where=u > 0, out=np.zeros_like(tp, dtype=float))
        present = tc > 0
        out = {
            "pixel_accuracy": float(tp.sum() / max(1, cm.sum())),
            "mean_iou_evaluated": float(iou[present].mean()),
            "iou": {cls_names[i]: (round(float(iou[i]), 4) if present[i] else None) for i in range(len(cls_names))},
        }
        if food_slice:
            fp = present.copy()
            fp[0] = False
            out["food_mean_iou"] = float(iou[fp].mean())
            out["evaluated_food_classes"] = int(fp.sum())
        return out

    s_food = summarize(conf_food, names[:32], food_slice=True)
    s_34 = summarize(conf_34, names, food_slice=False)
    return {
        "onnx": str(onnx_path),
        "max_side": max_side,
        "prob_threshold": prob_threshold,
        "tta": tta,
        "food_mean_iou_vs_baseline_0.5224": round(s_food["food_mean_iou"], 4),
        "evaluated_food_classes": s_food["evaluated_food_classes"],
        "all_34_mean_iou": round(s_34["mean_iou_evaluated"], 4),
        "all_34_pixel_accuracy": round(s_34["pixel_accuracy"], 4),
        "tray_iou": s_34["iou"].get("tray"),
        "cutlery_iou": s_34["iou"].get("cutlery"),
        "food_iou": s_food["iou"],
        "images": per_img,
    }


def build_focal_tversky_loss_cls():
    from ultralytics.utils.loss import SemanticSegmentationLoss

    class FocalTverskySemanticLoss(SemanticSegmentationLoss):
        """Class-weighted Focal CE (gamma=1.5) + Present-Class Tversky/Dice loss for long-tail food segmentation."""

        def _ce_loss(self, preds, masks, valid):
            logits = preds.permute(0, 2, 3, 1).reshape(-1, self.nc).float()
            target = masks.reshape(-1).long()
            w = self.ce.weight.float() if self.ce.weight is not None else None
            ce_raw = F.cross_entropy(logits, target, weight=w, ignore_index=255, reduction="none")
            valid_ce = ce_raw[valid]
            if valid_ce.numel() == 0:
                return ce_raw.sum() * 0.0
            with torch.no_grad():
                log_probs = F.log_softmax(logits[valid], dim=-1)
                pt = torch.exp(log_probs.gather(1, target[valid].unsqueeze(1)).squeeze(1))
                focal = (1.0 - pt).clamp(min=0.0, max=1.0) ** 1.5
            denom = valid.sum() if w is None else w[target[valid]].sum()
            return (valid_ce * focal).sum() / (denom + (denom == 0))

        def _dice_loss(self, preds, masks, valid):
            valid_4d = valid.reshape_as(masks)[:, None]
            pred_soft = F.softmax(preds.float(), dim=1) * valid_4d
            target = (masks[:, None] == torch.arange(self.nc, device=masks.device)[:, None, None]) & valid_4d
            tp = (pred_soft * target).sum((0, 2, 3))
            fp = (pred_soft * ((~target) & valid_4d)).sum((0, 2, 3))
            fn = ((1.0 - pred_soft) * target).sum((0, 2, 3))
            tversky = (tp + 1.0) / (tp + 0.35 * fp + 0.65 * fn + 1.0)
            loss_per_cls = 1.0 - tversky
            present = target.sum((0, 2, 3)) > 0
            if present.any():
                return 0.75 * loss_per_cls[present].mean() + 0.25 * loss_per_cls.mean()
            return loss_per_cls.mean()

    return FocalTverskySemanticLoss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_YAML)
    parser.add_argument("--weights", type=Path, default=BASE_WEIGHTS)
    parser.add_argument("--name", default="sem_v2_512")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--cls-pw", type=float, default=1.0)
    parser.add_argument("--eval-only", type=Path)
    args = parser.parse_args()

    test_img_dir = args.data.parent / "images" / "test"
    test_mask_dir = args.data.parent / "masks" / "test"

    if args.eval_only:
        res_raw = evaluate_logits_onnx(args.eval_only, test_img_dir, test_mask_dir, CLASSES_JSON, max_side=args.imgsz, prob_threshold=0.0, tta=False)
        res_tta = evaluate_logits_onnx(args.eval_only, test_img_dir, test_mask_dir, CLASSES_JSON, max_side=args.imgsz, prob_threshold=0.40, tta=True)
        print("=== RAW ===", json.dumps(res_raw, ensure_ascii=False, indent=2))
        print("=== TTA + THR ===", json.dumps(res_tta, ensure_ascii=False, indent=2))
        return

    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(PROJECT / "detection" / ".cache" / "ultralytics")
    os.environ["MPLCONFIGDIR"] = str(PROJECT / "detection" / ".cache" / "matplotlib")
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

    from ultralytics.models.yolo.semantic import SemanticSegmentationTrainer
    LossCls = build_focal_tversky_loss_cls()

    class FoodSemanticTrainer(SemanticSegmentationTrainer):
        def set_class_weights(self):
            super().set_class_weights()
            # Assign directly to model.criterion (stripped cleanly by save_model without pickling custom lambdas)
            self.model.criterion = LossCls(self.model)

    device = 0 if torch.cuda.is_available() else "cpu"
    print("Training YOLO26n-sem v2 on:", torch.cuda.get_device_name(0) if device == 0 else "CPU")
    overrides = dict(
        model=str(args.weights.resolve()),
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
        patience=15,
        seed=42,
        deterministic=False,
        cls_pw=args.cls_pw,
        mosaic=0.0,
        mixup=0.0,
        cutmix=0.0,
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
    trainer = FoodSemanticTrainer(overrides=overrides)
    trainer.train()

    best_pt = Path(trainer.best)
    run_dir = best_pt.parent.parent
    logits_onnx = run_dir / "food_yolo26n_sem_v2_logits.onnx"
    export_logits_onnx(best_pt, logits_onnx, imgsz=args.imgsz)

    # Also export standard uint8 ONNX for backward-compatible packaging
    from ultralytics import YOLO
    with TemporaryDirectory(prefix="sem_uint8_") as tmp:
        snap = shutil.copy2(best_pt, Path(tmp) / "best.pt")
        ex = YOLO(str(snap), task="semantic")
        uint8_path = ex.export(format="onnx", imgsz=args.imgsz, dynamic=True, opset=17, simplify=False, batch=1, device="cpu")
        shutil.copy2(uint8_path, run_dir / "food_yolo26n_sem_v2_uint8.onnx")

    eval_raw = evaluate_logits_onnx(logits_onnx, test_img_dir, test_mask_dir, CLASSES_JSON, max_side=args.imgsz, prob_threshold=0.0, tta=False)
    eval_tta = evaluate_logits_onnx(logits_onnx, test_img_dir, test_mask_dir, CLASSES_JSON, max_side=args.imgsz, prob_threshold=0.40, tta=True)
    report = {"best_pt": str(best_pt), "eval_raw": eval_raw, "eval_tta_thr": eval_tta}
    (run_dir / "test_eval_sem_v2.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== EVAL SUMMARY ===")
    print("Raw food_mean_iou:", eval_raw["food_mean_iou_vs_baseline_0.5224"], "| 34-class mIoU:", eval_raw["all_34_mean_iou"])
    print("TTA+Thr food_mean_iou:", eval_tta["food_mean_iou_vs_baseline_0.5224"], "| 34-class mIoU:", eval_tta["all_34_mean_iou"])


if __name__ == "__main__":
    main()
