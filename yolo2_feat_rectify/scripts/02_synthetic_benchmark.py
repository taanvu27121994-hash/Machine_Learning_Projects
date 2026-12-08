"""R1/R2 comparison on synthetic views with known homographies.

For every source tray we generate the six fixed viewpoints from the existing
yolo2 benchmark (plus a known H), then evaluate:
  - geometry-only: true warped tray mask -> quad
  - end-to-end:   semantic ONNX on the warped image -> quad
Both the baseline and the R2 multi-hypothesis rectifier are scored against the
exact warped ground-truth quad.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from rectify import baseline, geometry, metrics
from rectify.data import (SemanticPredictor, build_remap, imread_u, list_images,
                          load_classes, pseudo_gt_quad, raw_to_sem, read_raw_mask,
                          scene_of, tray_extent)
from rectify.synthetic import make_views


def _eval_quad(quad, method, sem, gt_quad, quality_ok, geom_valid, score=None):
    rec = {
        "method": method,
        "quality_ok": bool(quality_ok),
        "geom_valid": bool(geom_valid),
        "score": None if score is None else round(float(score), 4),
        "corner_px": None, "corner_norm": None, "projected_ar": None,
        "extent_iou": None, "fg_coverage": None, "fg_border": None, "food_area_cm2": None,
    }
    if quad is None:
        return rec
    px, norm = metrics.corner_error(quad, gt_quad)
    rec["corner_px"] = round(px, 3)
    rec["corner_norm"] = round(norm, 5)
    rec["projected_ar"] = round(metrics.projected_ar(quad), 4)
    extent = tray_extent(sem)
    rec["extent_iou"] = round(metrics.quad_iou_with_mask(quad, extent), 4)
    warped_extent = metrics.warp_tray(extent, quad)
    rec["fg_coverage"] = round(float((warped_extent > 0).mean()), 4)
    rec["fg_border"] = round(metrics.border_score(warped_extent), 4)
    dst = np.array([[0, 0], [C.OUT_W - 1, 0], [C.OUT_W - 1, C.OUT_H - 1], [0, C.OUT_H - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(np.asarray(quad, dtype=np.float32), dst)
    warped_sem = cv2.warpPerspective(sem, H, (C.OUT_W, C.OUT_H), flags=cv2.INTER_NEAREST)
    food_px = int(((warped_sem >= 1) & (warped_sem <= 31)).sum())
    rec["food_area_cm2"] = round(food_px / float(C.OUT_W * C.OUT_H) * C.TRAY_W_CM * C.TRAY_H_CM, 3)
    return rec


def _run(frame, sem, gt_quad, method_name):
    if method_name == "baseline":
        tray = (sem == C.TRAY_ID).astype(np.uint8)
        quad, method = baseline.fit_quad_from_edges(tray)
        if quad is None:
            return _eval_quad(None, method, sem, gt_quad, False, False)
        valid, _, _, _ = baseline.quad_metrics(quad, sem.shape[1], sem.shape[0])
        return _eval_quad(quad, method, sem, gt_quad, valid, valid)

    quad, method, det, _ = geometry.fit_quad_r2(frame, sem)
    if quad is None:
        return _eval_quad(None, method, sem, gt_quad, False, False)
    valid, _, _, _ = baseline.quad_metrics(quad, sem.shape[1], sem.shape[0])
    q_ok = geometry.r2_quality_ok(det, valid)
    return _eval_quad(quad, method, sem, gt_quad, q_ok, valid, det.get("total"))


def _summary(records):
    def vals(k):
        return [r[k] for r in records if r.get(k) is not None]

    out = {
        "n": len(records),
        "quality_ok_rate": round(float(np.mean([r["quality_ok"] for r in records])), 4) if records else None,
        "geom_valid_rate": round(float(np.mean([r["geom_valid"] for r in records])), 4) if records else None,
        "corner_px": metrics.summarize(vals("corner_px")),
        "corner_norm": metrics.summarize(vals("corner_norm")),
        "projected_ar": metrics.summarize(vals("projected_ar")),
        "extent_iou": metrics.summarize(vals("extent_iou")),
        "fg_coverage": metrics.summarize(vals("fg_coverage")),
        "fg_border": metrics.summarize(vals("fg_border")),
        "score": metrics.summarize(vals("score")),
        "methods": {m: sum(1 for r in records if r["method"] == m) for m in sorted({r["method"] for r in records})},
    }
    # area CV across views, per image+source
    groups = defaultdict(list)
    for r in records:
        if not r["quality_ok"]:
            continue
        groups[(r["image"], r["source"])].append(r["food_area_cm2"])
    cvs = [metrics.area_cv(v) for v in groups.values()
           if len(v) >= 3 and all(x is not None for x in v)]
    cvs = [c for c in cvs if c is not None]
    out["area_cv"] = metrics.summarize(cvs)
    out["area_cv_mean"] = round(float(np.mean(cvs)), 4) if cvs else None
    out["area_cv_groups"] = len(cvs)

    # Quality-flag precision/recall and score AUROC against a "good rectification" label.
    valid = [r for r in records if r.get("corner_norm") is not None]
    if valid:
        good = [1 if r["corner_norm"] <= 0.03 else 0 for r in valid]
        ok = [1 if r["quality_ok"] else 0 for r in valid]
        tp = sum(1 for g, o in zip(good, ok) if g and o)
        fp = sum(1 for g, o in zip(good, ok) if (not g) and o)
        fn = sum(1 for g, o in zip(good, ok) if g and (not o))
        out["quality_precision_good"] = round(tp / max(tp + fp, 1), 4)
        out["quality_recall_good"] = round(tp / max(tp + fn, 1), 4)
        scores = [r.get("score") for r in valid if r.get("score") is not None]
        labels = [g for r, g in zip(valid, good) if r.get("score") is not None]
        out["auroc_good_by_score"] = metrics.auroc(scores, labels)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-step", type=int, default=40, help="take every Nth training image")
    ap.add_argument("--no-pred", action="store_true")
    args = ap.parse_args()

    remap = build_remap(load_classes())
    predictor = None if args.no_pred else SemanticPredictor()

    jobs = [("test", list_images(C.TEST_IMG), C.TEST_MASK)]
    jobs.append(("train", list_images(C.TRAIN_IMG)[::args.train_step], C.TRAIN_MASK))

    records = []
    t0 = time.time()
    for split, images, mask_dir in jobs:
        print(f"[{split}] {len(images)} source trays", flush=True)
        for n, img_path in enumerate(images, 1):
            stem = img_path.stem
            frame = imread_u(img_path)
            sem_gt = raw_to_sem(read_raw_mask(mask_dir / f"{stem}.png"), remap)
            extent = tray_extent(sem_gt)
            gt_quad0, _ = pseudo_gt_quad(extent)
            if gt_quad0 is None:
                continue
            views = make_views(frame, sem_gt, gt_quad0)
            for view in views:
                for source, sem in (("gt", view["sem"]),):
                    for method_name in ("baseline", "r2"):
                        rec = _run(view["image"], sem, view["gt_quad"], method_name)
                        rec.update({"split": split, "image": stem, "scene": scene_of(stem),
                                    "view": view["name"], "source": source, "method_name": method_name})
                        records.append(rec)
                if predictor is not None:
                    sem_pred = predictor.predict(view["image"])
                    for method_name in ("baseline", "r2"):
                        rec = _run(view["image"], sem_pred, view["gt_quad"], method_name)
                        rec.update({"split": split, "image": stem, "scene": scene_of(stem),
                                    "view": view["name"], "source": "pred", "method_name": method_name})
                        records.append(rec)
            if n % 10 == 0:
                print(f"  {n}/{len(images)} trays, {len(records)} records", flush=True)

    summary = {}
    for source in ("gt", "pred"):
        for method_name in ("baseline", "r2"):
            sub = [r for r in records if r["source"] == source and r["method_name"] == method_name]
            if sub:
                summary[f"{source}/{method_name}"] = _summary(sub)
    summary["_meta"] = {
        "elapsed_sec": round(time.time() - t0, 1),
        "views": 6,
        "out_w": C.OUT_W, "out_h": C.OUT_H,
        "train_step": args.train_step,
        "pred": not args.no_pred,
    }

    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "synthetic_records.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    (C.RESULTS / "synthetic_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    for key, s in summary.items():
        if key.startswith("_"):
            continue
        print(f"[{key}] n={s['n']} quality_ok={s['quality_ok_rate']} geom={s['geom_valid_rate']} "
              f"corner_px={s['corner_px'].get('median')} AR={s['projected_ar'].get('mean')} "
              f"area_cv={s['area_cv_mean']}", flush=True)
    print(f"done in {time.time() - t0:.1f}s -> {C.RESULTS}", flush=True)


if __name__ == "__main__":
    main()
