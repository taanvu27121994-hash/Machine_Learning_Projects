"""Downstream impact of R3 corners on rectification / nutrition inputs.

Same 6 fixed synthetic views and same metric definitions as
scripts/02_synthetic_benchmark.py.  R3 corners are predicted directly on the
warped image; baseline/R2 numbers are reused from results/synthetic_records.json
so the comparison is on identical (image, view) pairs.

Metrics: corner error, extent IoU, foreground coverage, border fill, and the
coefficient of variation of food area (cm^2) across views of the same tray.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

import config as C
from rectify import baseline, metrics
from rectify.data import (build_remap, imread_u, load_classes, raw_to_sem,
                          read_raw_mask, tray_extent)
from rectify.r3.evaluate import load_model, predict_canvas
from rectify.synthetic import make_views


def eval_quad(quad, sem, gt_quad, view_image, quality_ok, method_name):
    rec = {
        "method": method_name,
        "quality_ok": bool(quality_ok),
        "geom_valid": bool(quality_ok),
        "corner_px": None, "corner_norm": None, "projected_ar": None,
        "extent_iou": None, "fg_coverage": None, "fg_border": None,
        "food_area_cm2": None,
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
    dst = np.array([[0, 0], [C.OUT_W - 1, 0], [C.OUT_W - 1, C.OUT_H - 1],
                    [0, C.OUT_H - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(np.asarray(quad, dtype=np.float32), dst)
    warped_sem = cv2.warpPerspective(sem, H, (C.OUT_W, C.OUT_H), flags=cv2.INTER_NEAREST)
    food_px = int(((warped_sem >= 1) & (warped_sem <= 31)).sum())
    rec["food_area_cm2"] = round(food_px / float(C.OUT_W * C.OUT_H)
                                 * C.TRAY_W_CM * C.TRAY_H_CM, 3)
    return rec


def summarize(records):
    def vals(k):
        return [r[k] for r in records if r.get(k) is not None]

    out = {
        "n": len(records),
        "quality_ok_rate": round(float(np.mean([r["quality_ok"] for r in records])), 4)
        if records else None,
        "corner_px": metrics.summarize(vals("corner_px")),
        "extent_iou": metrics.summarize(vals("extent_iou")),
        "fg_coverage": metrics.summarize(vals("fg_coverage")),
        "fg_border": metrics.summarize(vals("fg_border")),
    }
    groups = defaultdict(list)
    for r in records:
        if r["quality_ok"] and r["food_area_cm2"] is not None:
            groups[r["image"]].append(r["food_area_cm2"])
    cvs = [metrics.area_cv(v) for v in groups.values()
           if len(v) >= 3 and all(x is not None for x in v)]
    cvs = [c for c in cvs if c is not None]
    out["area_cv_mean"] = round(float(np.mean(cvs)), 4) if cvs else None
    out["area_cv_median"] = round(float(np.median(cvs)), 4) if cvs else None
    out["area_cv_groups"] = len(cvs)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(C.PROJECT / "checkpoints" / "r3" / "best.pt"))
    ap.add_argument("--out", default=str(C.RESULTS))
    args = ap.parse_args()
    out_dir = Path(args.out)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(Path(args.checkpoint), device)
    remap = build_remap(load_classes())
    labels = json.loads((C.RESULTS / "r3_labels.json").read_text(encoding="utf-8"))
    by_stem = {r["stem"]: r for r in labels["train"] + labels["test"]}
    existing = json.loads((C.RESULTS / "synthetic_records.json").read_text(encoding="utf-8"))
    conf_thr = json.loads((C.RESULTS / "r3_summary.json").read_text(
        encoding="utf-8"))["real_all"]["conf_thr"]

    wanted = defaultdict(set)
    for r in existing:
        wanted[r["image"]].add(r["view"])

    rows, views_all = [], []
    for stem, view_names in sorted(wanted.items()):
        rec = by_stem[stem]
        frame = imread_u(Path(rec["image"]))
        sem_gt = raw_to_sem(read_raw_mask(Path(rec["mask"])), remap)
        gt_quad = np.asarray(rec["quad"], dtype=np.float32)
        views = [v for v in make_views(frame, sem_gt, gt_quad) if v["name"] in view_names]
        if not views:
            continue
        preds, confs = predict_canvas(model, [v["image"] for v in views], device)
        img_w, img_h = views[0]["image"].shape[1], views[0]["image"].shape[0]
        for view, pred, conf in zip(views, preds, confs):
            # NOTE: do not reuse baseline.quad_metrics here -- its AR 1.32-1.92 /
            # symmetry >= 0.72 checks assume the original camera view and reject
            # correct quads under the stronger synthetic pitch views.
            is_convex = bool(cv2.isContourConvex(np.round(pred).astype(np.int32)))
            in_bounds = bool(np.all(pred[:, 0] >= -0.1 * img_w)
                             and np.all(pred[:, 0] <= 1.1 * img_w)
                             and np.all(pred[:, 1] >= -0.1 * img_h)
                             and np.all(pred[:, 1] <= 1.1 * img_h))
            q_ok = bool(is_convex and in_bounds and conf >= conf_thr)
            r = eval_quad(pred, view["sem"], view["gt_quad"], view["image"], q_ok, "r3")
            r.update({"image": stem, "scene": rec["scene"], "split": rec["split"],
                      "view": view["name"], "source": "r3", "conf": round(float(conf), 4)})
            rows.append(r)

    (out_dir / "r3_downstream_records.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    keys = {(r["image"], r["view"]) for r in rows}
    summary = {"r3": summarize(rows)}
    for method_name in ("baseline", "r2"):
        sub = [dict(r) for r in existing
               if r["method_name"] == method_name and r["source"] == "gt"
               and (r["image"], r["view"]) in keys]
        summary[f"gt/{method_name}"] = summarize(sub)

    (out_dir / "r3_downstream_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    def med(entry, key):
        v = entry.get(key) or {}
        return v.get("median")

    lines = ["# R3 下游影响（拉正 / 面积稳定性）", "",
             f"样本：{len(keys)} 个（image, view）对；R3 置信度阈值 {conf_thr:.4f}", "",
             "| 方法 | 质量通过率 | 角点中位数 px | extent IoU 中位数 | "
             "前景覆盖 中位数 | 边界贴合 中位数 | 面积 CV 均值 | 面积 CV 中位数 |",
             "|---|---|---|---|---|---|---|---|"]
    for name in ("gt/baseline", "gt/r2", "r3"):
        s = summary[name]
        lines.append(
            f"| {name} | {s['quality_ok_rate']} | {med(s, 'corner_px')} | "
            f"{med(s, 'extent_iou')} | {med(s, 'fg_coverage')} | "
            f"{med(s, 'fg_border')} | {s['area_cv_mean']} | {s['area_cv_median']} |")
    lines += ["", "面积 CV 越低表示同一托盘在不同视角下拉正后的食物面积越稳定。"]
    (out_dir / "r3_downstream_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
