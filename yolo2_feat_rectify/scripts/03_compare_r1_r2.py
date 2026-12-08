"""R2 real-frame audit + side-by-side comparison with the R1 baseline."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from rectify import audit, baseline, geometry, metrics, visualize
from rectify.data import (SemanticPredictor, build_remap, imread_u, imwrite_u,
                          list_images, load_classes, raw_to_sem, read_raw_mask)


def _row(s: dict) -> dict:
    return {
        "n": s["n"],
        "quality_ok_rate": s["quality_ok_rate"],
        "fallback_rate": s["fallback_rate"],
        "corner_px_mean": s["corner_px"].get("mean"),
        "corner_px_median": s["corner_px"].get("median"),
        "corner_norm_median": s["corner_norm"].get("median"),
        "ar_mean": s["projected_ar"].get("mean"),
        "ar_std": s["projected_ar"].get("std"),
        "extent_iou_mean": s["extent_iou"].get("mean"),
        "fg_coverage_mean": s["fg_coverage"].get("mean"),
        "fg_border_mean": s["fg_border"].get("mean"),
        "score_mean": s["score"].get("mean"),
    }


def _md_table(rows: dict) -> str:
    cols = ["方法", "n", "quality_ok", "fallback", "角点中位数(px)", "角点均值(px)",
            "AR 均值±std", "extent IoU", "前景覆盖", "边界贴合"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, r in rows.items():
        lines.append(
            f"| {name} | {r['n']} | {r['quality_ok_rate']} | {r['fallback_rate']} | "
            f"{r['corner_px_median']} | {r['corner_px_mean']} | "
            f"{r['ar_mean']}±{r['ar_std']} | {r['extent_iou_mean']} | "
            f"{r['fg_coverage_mean']} | {r['fg_border_mean']} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--no-pred", action="store_true")
    args = ap.parse_args()

    base_path = C.RESULTS / "baseline_records.json"
    if not base_path.is_file():
        raise SystemExit("缺少 baseline_records.json，请先运行 scripts/01_audit_baseline.py")

    remap = build_remap(load_classes())
    predictor = None if args.no_pred else SemanticPredictor()

    jobs = [("train", list_images(C.TRAIN_IMG), C.TRAIN_MASK),
            ("test", list_images(C.TEST_IMG), C.TEST_MASK)]
    r2_records = []
    t0 = time.time()
    for split, images, mask_dir in jobs:
        split_step = 1 if split == "test" else args.step
        print(f"[r2/{split}] {len(images)} frames, step={split_step}", flush=True)
        recs = audit.audit_real(images, mask_dir, remap, predictor=predictor,
                                method_name="r2", limit=args.limit, step=split_step)
        for r in recs:
            r["split"] = split
        r2_records.extend(recs)

    r2_summary = audit.summarize_records(r2_records)
    r2_summary["_meta"] = {
        "elapsed_sec": round(time.time() - t0, 1), "limit": args.limit,
        "step": args.step, "pred": not args.no_pred,
        "out_w": C.OUT_W, "out_h": C.OUT_H,
    }
    audit.save_records(r2_records, C.RESULTS / "r2_records.json")
    (C.RESULTS / "r2_summary.json").write_text(
        json.dumps(r2_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compare on exactly the same frames: if R2 was sampled, filter baseline too.
    base_records_all = json.loads(base_path.read_text(encoding="utf-8"))
    r2_keys = {(r["stem"], r["source"]) for r in r2_records}
    base_records = [r for r in base_records_all if (r["stem"], r["source"]) in r2_keys]
    base_summary = audit.summarize_records(base_records)
    (C.RESULTS / "baseline_summary_sampled.json").write_text(
        json.dumps(base_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    comparison = {"real": {}, "synthetic": None, "meta": r2_summary["_meta"]}
    for source in ("gt", "pred"):
        if source not in base_summary or source not in r2_summary:
            continue
        comparison["real"][source] = {
            "all": {"baseline": _row(base_summary[source]["all"]),
                    "r2": _row(r2_summary[source]["all"])},
            "approx_gt_only": {"baseline": _row(base_summary[source]["approx_gt_only"]),
                               "r2": _row(r2_summary[source]["approx_gt_only"])},
        }

    syn_path = C.RESULTS / "synthetic_summary.json"
    syn = json.loads(syn_path.read_text(encoding="utf-8")) if syn_path.is_file() else None
    if syn:
        comparison["synthetic"] = {k: v for k, v in syn.items() if not k.startswith("_")}

    (C.RESULTS / "comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# 视图矫正 R1 / R2 对比", ""]
    md.append(f"输出规范：{C.OUT_W}x{C.OUT_H}（42:26）；真实帧 {base_summary.get('gt', {}).get('all', {}).get('n', 0)} 条记录/来源。")
    md.append("")
    for source, label in (("gt", "真实帧 · 真值掩码（纯几何）"), ("pred", "真实帧 · 预测掩码（端到端）")):
        if source not in comparison["real"]:
            continue
        md.append(f"## {label}")
        md.append("")
        md.append(_md_table(comparison["real"][source]["all"]))
        md.append("")
        md.append("排除伪真值本身退回 minAreaRect 的样本后：")
        md.append("")
        md.append(_md_table(comparison["real"][source]["approx_gt_only"]))
        md.append("")
    if syn:
        md.append("## 合成视角（已知 Homography，6 视角/张）")
        md.append("")
        rows = {}
        for key in ("gt/baseline", "gt/r2", "pred/baseline", "pred/r2"):
            if key in syn:
                s = syn[key]
                rows[key] = {
                    "n": s["n"], "quality_ok_rate": s["quality_ok_rate"],
                    "fallback_rate": None, "corner_px_median": s["corner_px"].get("median"),
                    "corner_px_mean": s["corner_px"].get("mean"),
                    "ar_mean": s["projected_ar"].get("mean"), "ar_std": s["projected_ar"].get("std"),
                    "extent_iou_mean": s["extent_iou"].get("mean"),
                    "fg_coverage_mean": s["fg_coverage"].get("mean"),
                    "fg_border_mean": s["fg_border"].get("mean"),
                }
        md.append(_md_table(rows))
        md.append("")
        for key in ("gt/baseline", "gt/r2", "pred/baseline", "pred/r2"):
            if key in syn:
                md.append(f"- {key}: area CV = {syn[key].get('area_cv_mean')} "
                          f"(groups={syn[key].get('area_cv_groups')})")
        md.append("")
    md.append("## 说明")
    md.append("- `quality_ok`：基线是几何合法性；R2 还要求置信度 ≥0.65 且拉正后前景覆盖率 ≥0.60，因此两列不能直接等同。")
    md.append("- `geom_valid`/fallback：更中性的几何指标，见 JSON。")
    md.append("- 真实帧角点误差用真值掩码的 approxPolyDP 伪真值；合成视角用已知 H 的精确真值。")
    (C.RESULTS / "comparison.md").write_text("\n".join(md), encoding="utf-8")

    # Visual comparison on the 8 test trays
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    for img_path in list_images(C.TEST_IMG):
        stem = img_path.stem
        frame = imread_u(img_path)
        sem_gt = raw_to_sem(read_raw_mask(C.TEST_MASK / f"{stem}.png"), remap)
        sem_pred = predictor.predict(frame) if predictor is not None else sem_gt
        for tag, sem in (("gt", sem_gt), ("pred", sem_pred)):
            b = baseline.rectify_tray(frame, sem)
            r = geometry.rectify_tray_r2(frame, sem)
            vis = visualize.side_by_side(frame, b, r, title=f"{stem} {tag}")
            imwrite_u(C.FIGURES / f"{stem}_{tag}.jpg", vis)

    for source in ("gt", "pred"):
        if source in r2_summary:
            s = r2_summary[source]["all"]
            print(f"[r2/{source}] n={s['n']} quality_ok={s['quality_ok_rate']} "
                  f"fallback={s['fallback_rate']} corner_px={s['corner_px'].get('median')} "
                  f"AR={s['projected_ar'].get('mean')}±{s['projected_ar'].get('std')}", flush=True)
    print(f"done in {time.time() - t0:.1f}s -> {C.RESULTS}", flush=True)


if __name__ == "__main__":
    main()
