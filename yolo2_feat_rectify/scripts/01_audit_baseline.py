"""R1: audit the existing (baseline) rectifier on all real frames.

Two inputs are evaluated for every frame:
  gt   - the true course mask (isolates the geometry algorithm)
  pred - the yolo2 semantic ONNX (end-to-end behaviour)

Outputs: results/baseline_records.json, results/baseline_summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from rectify import audit
from rectify.data import SemanticPredictor, build_remap, list_images, load_classes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="limit frames per split for a quick run")
    ap.add_argument("--step", type=int, default=1, help="take every Nth frame")
    ap.add_argument("--no-pred", action="store_true", help="skip the ONNX prediction audit")
    ap.add_argument("--test-only", action="store_true")
    args = ap.parse_args()

    remap = build_remap(load_classes())
    predictor = None if args.no_pred else SemanticPredictor()

    jobs = []
    if not args.test_only:
        jobs.append(("train", list_images(C.TRAIN_IMG), C.TRAIN_MASK))
    jobs.append(("test", list_images(C.TEST_IMG), C.TEST_MASK))

    all_records = []
    t0 = time.time()
    for split, images, mask_dir in jobs:
        print(f"[{split}] {len(images)} frames, step={args.step}", flush=True)
        recs = audit.audit_real(images, mask_dir, remap, predictor=predictor,
                                method_name="baseline", limit=args.limit, step=args.step)
        for r in recs:
            r["split"] = split
        all_records.extend(recs)

    summary = audit.summarize_records(all_records)
    summary["_meta"] = {
        "elapsed_sec": round(time.time() - t0, 1),
        "limit": args.limit,
        "step": args.step,
        "pred": not args.no_pred,
        "out_w": C.OUT_W,
        "out_h": C.OUT_H,
        "tray_ar": round(C.TRAY_AR, 6),
    }
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    audit.save_records(all_records, C.RESULTS / "baseline_records.json")
    (C.RESULTS / "baseline_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    for source in ("gt", "pred"):
        if source in summary:
            s = summary[source]["all"]
            print(f"[baseline/{source}] n={s['n']} quality_ok={s['quality_ok_rate']} "
                  f"fallback={s['fallback_rate']} corner_px={s['corner_px'].get('median')} "
                  f"AR={s['projected_ar'].get('mean')}±{s['projected_ar'].get('std')}", flush=True)
    print(f"done in {time.time() - t0:.1f}s -> {C.RESULTS}", flush=True)


if __name__ == "__main__":
    main()
