"""Unified benchmark comparing Baseline vs Improved models across:
1) Semantic segmentation (food_mean_iou, 34-class mIoU, rare-class IoU)
2) Object detection (TP/FP/FN, Precision/Recall/F1, ExactCountImgs)
3) Instance segmentation (YOLO26n-seg mask mAP & roastlamb/gravy overlap)
4) Det + Sem fusion
5) Homography cross-view area stability (CV before vs after rectification)
6) Progressive-eating (0/25/50/75%) portion & kcal tracking linearity
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "pipeline"))
sys.path.insert(0, str(PROJECT / "semantic"))
sys.path.insert(0, str(PROJECT / "detection"))
sys.path.insert(0, str(PROJECT / "instance"))

from homography_nutrition import fuse_det_and_sem, rectify_tray  # noqa: E402
from run_full_pipeline import UnifiedFoodAnalyzer, run_progressive_eating_ablation  # noqa: E402
from train_detector_v2 import evaluate_onnx as eval_det_onnx  # noqa: E402
from train_semantic_v2 import evaluate_logits_onnx as eval_sem_logits  # noqa: E402
from train_seg import evaluate_instance_as_semantic_and_det  # noqa: E402


def imread_u(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), flags)


def eval_fused_on_test(analyzer: UnifiedFoodAnalyzer, test_img_dir: Path, test_mask_dir: Path, test_lbl_dir: Path) -> dict:
    """Evaluate Det+Sem fusion on both 32-class food_mean_iou and detection ExactCount."""
    names_34 = [c["name"] for c in analyzer.sem_classes]
    det_names = [c["name"] for c in analyzer.det_classes]
    conf_food = np.zeros((32, 32), dtype=np.int64)
    conf_34 = np.zeros((34, 34), dtype=np.int64)

    tp_tot, fp_tot, fn_tot, exact_imgs = 0, 0, 0, 0

    def iou_xyxy(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / max(ua, 1e-9)

    for img_path in sorted(test_img_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        frame = imread_u(img_path)
        h, w = frame.shape[:2]
        res = analyzer.analyze_image(frame)
        pred = res["fused_mask"]
        fused_dets = res["fused_dets"]

        gt = cv2.imdecode(np.frombuffer((test_mask_dir / f"{img_path.stem}.png").read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        valid = gt != 255
        conf_34 += np.bincount(gt[valid].astype(np.int64) * 34 + pred[valid].astype(np.int64), minlength=34 * 34).reshape((34, 34))
        gt_f = np.where((gt >= 1) & (gt <= 31), gt, 0)
        pr_f = np.where((pred >= 1) & (pred <= 31), pred, 0)
        conf_food += np.bincount(gt_f[valid].astype(np.int64) * 32 + pr_f[valid].astype(np.int64), minlength=32 * 32).reshape((32, 32))

        gts = []
        for line in (test_lbl_dir / f"{img_path.stem}.txt").read_text(encoding="ascii").splitlines():
            cid, xc, yc, bw, bh = [float(v) for v in line.split()]
            gts.append((det_names[int(cid)], [(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]))

        matched = set()
        tp, fp = 0, 0
        for pr in sorted(fused_dets, key=lambda x: -x["confidence"]):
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
            else:
                fp += 1
        fn = len(gts) - len(matched)
        tp_tot += tp
        fp_tot += fp
        fn_tot += fn
        if Counter(gc for gc, _ in gts) == Counter(p["class_name"] for p in fused_dets):
            exact_imgs += 1

    def calc_iou(cm):
        tp = np.diag(cm)
        tc = cm.sum(axis=1)
        u = tc + cm.sum(axis=0) - tp
        iou = np.divide(tp, u, where=u > 0, out=np.zeros_like(tp, dtype=float))
        return iou, tc > 0

    iou_f, pres_f = calc_iou(conf_food)
    fp_mask = pres_f.copy()
    fp_mask[0] = False
    iou_34, pres_34 = calc_iou(conf_34)

    prec = tp_tot / max(tp_tot + fp_tot, 1)
    rec = tp_tot / max(tp_tot + fn_tot, 1)
    return {
        "fused_food_mean_iou": round(float(iou_f[fp_mask].mean()), 4),
        "fused_34_mean_iou": round(float(iou_34[pres_34].mean()), 4),
        "fused_food_iou_by_class": {names_34[i]: (round(float(iou_f[i]), 4) if pres_f[i] else None) for i in range(1, 32)},
        "fused_det_tp": tp_tot,
        "fused_det_fp": fp_tot,
        "fused_det_fn": fn_tot,
        "fused_det_precision": round(prec, 4),
        "fused_det_recall": round(rec, 4),
        "fused_det_f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
        "fused_det_exact_count_images": f"{exact_imgs}/8",
    }


def _warp_projective_views(img: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Synthesize 6 realistic handheld camera viewpoints (distance zoom + 3D pitch/yaw projective tilt) on a dark tabletop."""
    h, w = img.shape[:2]
    cw, ch = 512, 320
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)

    # Destination corners inside 512x320 canvas simulating oblique smartphone/camera geometry
    view_specs = [
        ("overhead_1.0x", np.array([[48, 32], [464, 32], [464, 288], [48, 288]], dtype=np.float32)),
        ("scale_0.86x_rot10", np.array([[72, 42], [448, 66], [424, 278], [50, 254]], dtype=np.float32)),
        ("closeup_1.15x", np.array([[18, 14], [496, 14], [496, 308], [18, 308]], dtype=np.float32)),
        ("pitch_forward_24deg", np.array([[96, 56], [416, 56], [482, 272], [30, 272]], dtype=np.float32)),
        ("yaw_pitch_oblique_left", np.array([[66, 36], [430, 78], [472, 278], [38, 250]], dtype=np.float32)),
        ("yaw_pitch_oblique_right", np.array([[84, 72], [448, 34], [476, 252], [40, 278]], dtype=np.float32)),
    ]
    views = []
    for name, dst in view_specs:
        M = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(img, M, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=(10, 10, 10))
        views.append((name, warped))
    return views


def eval_homography_viewpoint_stability(analyzer: UnifiedFoodAnalyzer) -> dict:
    """Evaluate Homography stability on (1) 2D val rotations and (2) 3D projective camera viewpoints across test trays."""
    val_img_dir = PROJECT / "datasets_v2" / "semantic_34" / "images" / "val"
    target_suffixes = ("01", "02", "03", "04", "05", "36", "37", "38", "39", "73")
    val_results = {}

    for scene in ("1001a", "7001a"):
        raw_areas = defaultdict(list)
        rect_areas = defaultdict(list)
        ars = []
        valid_rects = 0
        total_frames = 0
        for suf in target_suffixes:
            p = val_img_dir / f"{scene}{suf}.jpg"
            if not p.is_file():
                continue
            total_frames += 1
            frame = imread_u(p)
            res = analyzer.analyze_image(frame)
            if res["rect"].quality_ok:
                valid_rects += 1
                ars.append(res["rect"].tray_aspect_ratio)
            for cid in range(1, 32):
                raw_px = int((res["fused_mask"] == cid).sum())
                rect_px = int((res["rect"].warped_mask == cid).sum())
                if raw_px > 100:
                    raw_areas[cid].append(raw_px)
                    rect_areas[cid].append(rect_px)

        raw_cvs = [np.std(v) / max(np.mean(v), 1e-6) for v in raw_areas.values() if len(v) >= 5]
        rect_cvs = [np.std(v) / max(np.mean(v), 1e-6) for v in rect_areas.values() if len(v) >= 5]
        val_results[scene] = {
            "frames_tested": total_frames,
            "quality_ok_rects": valid_rects,
            "mean_tray_aspect_ratio": round(float(np.mean(ars)), 4) if ars else None,
            "std_tray_aspect_ratio": round(float(np.std(ars)), 4) if ars else None,
            "mean_raw_area_cv": round(float(np.mean(raw_cvs)), 4) if raw_cvs else None,
            "mean_rectified_area_cv": round(float(np.mean(rect_cvs)), 4) if rect_cvs else None,
        }

    # 3D projective + scale stress test on all 8 unseen test trays
    test_img_dir = PROJECT / "datasets_v2" / "semantic_34" / "images" / "test"
    proj_raw_cvs, proj_rect_cvs, proj_ars = [], [], []
    proj_ok, proj_tot = 0, 0
    for img_path in sorted(test_img_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        base_img = imread_u(img_path)
        dish_raw = defaultdict(list)
        dish_cm2 = defaultdict(list)
        for _, v_img in _warp_projective_views(base_img):
            proj_tot += 1
            res = analyzer.analyze_image(v_img)
            if res["rect"].quality_ok:
                proj_ok += 1
                proj_ars.append(res["rect"].tray_aspect_ratio)
            for cid in range(1, 32):
                raw_px = int((res["fused_mask"] == cid).sum())
                if raw_px > 60:
                    dish_raw[cid].append(raw_px)
            for item in res["nutrition"]["items"]:
                dish_cm2[item["class_id"]].append(item["area_cm2"])
        for cid, vals in dish_raw.items():
            if len(vals) >= 4 and len(dish_cm2[cid]) >= 4:
                proj_raw_cvs.append(float(np.std(vals) / max(np.mean(vals), 1e-6)))
                proj_rect_cvs.append(float(np.std(dish_cm2[cid]) / max(np.mean(dish_cm2[cid]), 1e-6)))

    return {
        "val_2d_rotations": val_results,
        "test_3d_projective_6views": {
            "total_views_evaluated": proj_tot,
            "quality_ok_rects": proj_ok,
            "mean_tray_aspect_ratio": round(float(np.mean(proj_ars)), 4) if proj_ars else None,
            "std_tray_aspect_ratio": round(float(np.std(proj_ars)), 4) if proj_ars else None,
            "mean_raw_pixel_area_cv": round(float(np.mean(proj_raw_cvs)), 4) if proj_raw_cvs else None,
            "mean_homography_cm2_area_cv": round(float(np.mean(proj_rect_cvs)), 4) if proj_rect_cvs else None,
        },
    }


def main():
    out_dir = PROJECT / "pipeline_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    test_img_dir = PROJECT / "datasets_v2" / "semantic_34" / "images" / "test"
    test_mask_dir = PROJECT / "datasets_v2" / "semantic_34" / "masks" / "test"
    test_det_lbl_dir = PROJECT / "datasets_v2" / "detection_31" / "labels" / "test"
    sem_classes_json = PROJECT / "datasets_v2" / "semantic_34" / "classes.json"

    summary: dict = {}

    # 1. Baseline comparison references
    baseline_sem = json.loads((PROJECT / "semantic" / "测试评估.json").read_text(encoding="utf-8"))
    summary["baseline_semantic"] = {
        "food_mean_iou": round(baseline_sem["food_mean_iou"], 4),
        "zero_iou_classes": sorted(k for k, v in baseline_sem["iou"].items() if v == 0.0),
    }
    summary["baseline_detection_onnx"] = eval_det_onnx(
        PROJECT / "detection" / "model" / "food_yolo26n.onnx",
        test_img_dir,
        test_det_lbl_dir,
        imgsz=416,
        conf=0.25,
    )

    # 2. Improved models
    sem_v2_onnx = PROJECT / "runs_v2" / "sem_v2_512" / "food_yolo26n_sem_v2_logits.onnx"
    det_v2_onnx = PROJECT / "runs_v2" / "det_v2_512" / "food_yolo26n_v2.onnx"
    seg_pt = PROJECT / "runs_v2" / "inst_seg_512" / "weights" / "best.pt"

    if sem_v2_onnx.is_file():
        summary["improved_semantic_raw"] = eval_sem_logits(sem_v2_onnx, test_img_dir, test_mask_dir, sem_classes_json, max_side=512, prob_threshold=0.0, tta=False)
        summary["improved_semantic_tta_thr"] = eval_sem_logits(sem_v2_onnx, test_img_dir, test_mask_dir, sem_classes_json, max_side=512, prob_threshold=0.42, tta=True)

    if det_v2_onnx.is_file():
        summary["improved_detection_onnx"] = eval_det_onnx(det_v2_onnx, test_img_dir, test_det_lbl_dir, imgsz=512, conf=0.25)

    if seg_pt.is_file():
        summary["new_instance_seg_yolo26n_seg"] = evaluate_instance_as_semantic_and_det(seg_pt, PROJECT / "datasets_v2" / "instance_seg_31" / "data.yaml", imgsz=512)

    if sem_v2_onnx.is_file() and det_v2_onnx.is_file():
        analyzer = UnifiedFoodAnalyzer(sem_onnx=sem_v2_onnx, det_onnx=det_v2_onnx, imgsz=512, det_conf=0.25, sem_prob_thr=0.42, tta=True)
        summary["fused_det_plus_sem"] = eval_fused_on_test(analyzer, test_img_dir, test_mask_dir, test_det_lbl_dir)
        summary["homography_viewpoint_stability"] = eval_homography_viewpoint_stability(analyzer)
        summary["progressive_eating_ablation"] = run_progressive_eating_ablation(analyzer, test_img_dir, test_mask_dir, out_dir)["summary"]

        # Render full side-by-side visual reports on all 8 official test images
        vis_panels = []
        for p in sorted(test_img_dir.iterdir()):
            if p.suffix.lower() not in {".jpg", ".jpeg"}:
                continue
            im = imread_u(p)
            r = analyzer.analyze_image(im)
            panel = analyzer.render_report_panel(im, r, title=p.stem)
            vis_panels.append(panel)
            if p.stem in {"4003a", "7010a", "3004a"}:
                cv2.imencode(".jpg", panel)[1].tofile(str(out_dir / f"report_{p.stem}.jpg"))
        if vis_panels:
            cv2.imencode(".jpg", np.vstack(vis_panels[:4]))[1].tofile(str(out_dir / "test_reports_1_4.jpg"))
            cv2.imencode(".jpg", np.vstack(vis_panels[4:]))[1].tofile(str(out_dir / "test_reports_5_8.jpg"))

    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Benchmark saved to:", out_dir / "benchmark_summary.json")


if __name__ == "__main__":
    main()
