"""Compare precision candidates on source masks and curated boxes, using real scenes only."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "pipeline"))
from prepare_enhanced_datasets import DEFAULT_TRAIN, DEFAULT_TEST, VAL_SCENES, load_class_schema
from run_full_pipeline import UnifiedFoodAnalyzer, imread_u, fuse_det_and_sem
from precision_fusion import PrecisionFusion


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / max(1e-8, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def tile_candidates(analyzer, frame, dets, probs):
    h, w = frame.shape[:2]
    th, tw = max(1, round(h * 0.66)), max(1, round(w * 0.66))
    additions = []
    for y in sorted({0, h - th}):
        for x in sorted({0, w - tw}):
            for det in analyzer._run_det(frame[y : y + th, x : x + tw]):
                if det["confidence"] < 0.45:
                    continue
                l, t, r, b = det["box_xyxy"]
                if (
                    (x and l <= 2)
                    or (y and t <= 2)
                    or (x + tw < w and r >= tw - 2)
                    or (y + th < h and b >= th - 2)
                ):
                    continue
                box = [l + x, t + y, r + x, b + y]
                additions.append({**det, "box_xyxy": box})
    merged = list(dets)
    id_for = {c["name"]: c["id"] for c in analyzer.sem_classes}
    for d in sorted(additions, key=lambda v: -v["confidence"]):
        box = d["box_xyxy"]
        if any(iou(box, other["box_xyxy"]) > 0.28 for other in merged):
            continue
        x1, y1, x2, y2 = (int(round(a)) for a in box)
        support = probs[id_for[d["class_name"]], y1:y2, x1:x2]
        if support.size and (support.mean() >= 0.10 or d["confidence"] >= 0.85):
            merged.append(d)
    return merged


class Metrics:
    def __init__(self):
        self.cm = np.zeros((32, 32), np.int64)
        self.tp = self.fp = self.fn = self.exact = 0
        self.times = []

    def add(self, pred, dets, gt, labels, seconds):
        h, w = gt.shape
        valid = gt != 255
        g = np.where(gt <= 31, gt, 0)[valid].astype(np.intp)
        p = np.where(pred <= 31, pred, 0)[valid]
        self.cm += np.bincount(g * 32 + p, minlength=1024).reshape(32, 32)
        boxes = []
        for line in labels:
            cid, cx, cy, bw, bh = map(float, line.split())
            boxes.append(
                (int(cid), [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            )
        self.exact += Counter(c for c, _ in boxes) == Counter(d["class_id"] for d in dets)
        found = set()
        for d in sorted(dets, key=lambda v: -v["confidence"]):
            match = max(
                (
                    (iou(d["box_xyxy"], b), i)
                    for i, (c, b) in enumerate(boxes)
                    if i not in found and c == d["class_id"]
                ),
                default=(0, -1),
            )
            if match[0] >= 0.5:
                found.add(match[1])
        self.tp += len(found)
        self.fp += len(dets) - len(found)
        self.fn += len(boxes) - len(found)
        self.times.append(seconds)

    def result(self, names):
        tp = self.cm.diagonal()
        present = np.flatnonzero(self.cm.sum(1)[1:]) + 1
        iou_values = tp[present] / (self.cm.sum(1) + self.cm.sum(0) - tp)[present]
        return dict(
            images=len(self.times),
            food_miou=float(iou_values.mean()),
            exact=self.exact,
            tp=self.tp,
            fp=self.fp,
            fn=self.fn,
            median_ms=round(statistics.median(self.times) * 1000, 1),
            iou_by_class={names[i]: round(v, 5) for i, v in zip(present, iou_values)},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["selection", "validation", "test"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    classes, remap = load_class_schema()
    names = [c["name"] for c in classes]
    annotations = json.loads((PROJECT / "training_data/detection_labels.json").read_text(encoding="utf8"))
    assert annotations["class_names"] == names[1:32]
    records = {k: v for group in annotations["splits"].values() for k, v in group.items()}
    test = args.split == "test"
    root = DEFAULT_TEST if test else DEFAULT_TRAIN
    paths = sorted((root / ("XTest" if test else "XTrain")).glob("*.jpg"))
    if not test:
        paths = [p for p in paths if p.stem[:5] in VAL_SCENES]
        if args.split == "selection":
            paths = [p for p in paths if (int(p.stem[5:]) - 1) % 9 == 0]
    models = {s: UnifiedFoodAnalyzer(sem_size=s) for s in (512, 640)}
    gate = PrecisionFusion(classes)
    modes = ["original_512", "fusion_640", "learned_640", "confirmed_640"]
    if args.split == "selection":
        modes += ["tiles_640"]
    scores = {k: Metrics() for k in modes}
    for path in paths:
        frame = imread_u(path)
        gt = remap[imread_u(root / ("yTest" if test else "yTrain") / (path.stem + ".png"))[:, :, 0]]
        for size, model in models.items():
            start = time.perf_counter()
            probs = model.semantic_probabilities(frame)
            dets = model._run_det(frame)
            base, counted = fuse_det_and_sem(probs, dets, classes)
            elapsed = time.perf_counter() - start
            score = scores["original_512" if size == 512 else "fusion_640"]
            score.add(base, counted, gt, records[path.name]["labels"], elapsed)
            if size == 640:
                start = time.perf_counter()
                instances, masks = gate.segmenter.predict(frame)
                refined = gate.refine(probs, base, instances, masks)
                refined_seconds = elapsed + time.perf_counter() - start
                scores["learned_640"].add(
                    refined,
                    counted,
                    gt,
                    records[path.name]["labels"],
                    refined_seconds,
                )
                start = time.perf_counter()
                confirmed = gate.confirm_instances(probs, counted, instances, masks)
                scores["confirmed_640"].add(refined, confirmed, gt, records[path.name]["labels"],
                                            refined_seconds + time.perf_counter() - start)
                if "tiles_640" in scores:
                    start = time.perf_counter()
                    local = tile_candidates(model, frame, dets, probs)
                    tile_mask, tile_count = fuse_det_and_sem(probs, local, classes)
                    scores["tiles_640"].add(
                        tile_mask,
                        tile_count,
                        gt,
                        records[path.name]["labels"],
                        elapsed + time.perf_counter() - start,
                    )
    results = {k: s.result(names) for k, s in scores.items()}
    report = dict(
        split=args.split,
        files=[p.name for p in paths],
        results=results,
        latency_scope="CPU, model passes and mask fusion, excludes rectification and rendering",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    for k, v in results.items():
        print(k, {a: b for a, b in v.items() if a != "iou_by_class"}, flush=True)


if __name__ == "__main__":
    main()
