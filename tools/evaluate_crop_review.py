"""Evaluate counting policies against the curated portion boxes without tuning on the test split."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "pipeline"))
from crop_review import (
    CropReviewer,
    MODEL_PATH,
    remove_contained_additions,
    review_candidates,
    mirrored_proposals,
    contextual_review,
    overlap,
    contained_fraction,
)
from evaluate_precision import Metrics
from precision_fusion import GATE_PATH, PrecisionFusion
from prepare_enhanced_datasets import (
    DEFAULT_TRAIN,
    DEFAULT_TEST,
    VAL_SCENES,
    load_class_schema,
    scene_group,
)
from run_full_pipeline import UnifiedFoodAnalyzer, imread_u, fuse_det_and_sem


def confirm_second_view(counted, primary_view, mirror, votes, min_vote):
    """Require crop agreement before using mirrored detections. Reserve one box per portion."""
    result = list(counted)
    for proposal, local in zip(mirror, votes):
        cid = proposal["class_id"]
        vote = float(local[cid])
        if int(np.argmax(local)) != cid or vote < min_vote:
            continue
        confidence = proposal["confidence"]
        box = proposal["box_xyxy"]
        same_view = max(
            (float(d["review_scores"][cid]) for d in primary_view if overlap(box, d["box_xyxy"]) >= 0.50),
            default=0,
        )
        if confidence < 0.12 or (same_view < 0.08 and confidence < 0.60):
            continue
        match, index = max(
            ((overlap(box, d["box_xyxy"]), i) for i, d in enumerate(result)), default=(0, -1)
        )
        if match >= 0.35:
            old = result[index]
            if old["class_id"] == cid or old["confidence"] >= 0.55 or match < 0.60:
                continue
        else:
            index = None
        # A small fragment inside a counted item should not become another serving.
        left, top, right, bottom = box
        area = max((right - left) * (bottom - top), 1e-8)
        if any(
            d["class_id"] == cid
            and max(0, min(right, d["box_xyxy"][2]) - max(left, d["box_xyxy"][0]))
            * max(0, min(bottom, d["box_xyxy"][3]) - max(top, d["box_xyxy"][1]))
            >= 0.70 * area
            for d in result
        ):
            continue
        updated = {k: v for k, v in proposal.items() if not k.startswith("review_")}
        if index is None:
            result.append(updated)
        else:
            result[index] = updated
    return result


def consensus_review(counted, proposals, votes, mirror, instances, probs, classes, min_vote):
    """Accept a local label when a second appearance source independently supports it."""
    result = list(counted)
    for proposal, local in zip(proposals, votes):
        cid = int(local.argmax())
        if cid == 31 or local[cid] < min_vote or local[cid] - np.partition(local, -2)[-2] < 0.20:
            continue
        box = proposal["box_xyxy"]
        if proposal["confidence"] < 0.12:
            continue
        matched = max(((overlap(box, d["box_xyxy"]), i) for i, d in enumerate(result)), default=(0, -1))
        ov, idx = matched
        if ov >= 0.35 and (
            ov < 0.65 or result[idx]["class_id"] == cid or result[idx]["confidence"] >= 0.80
        ):
            continue
        x, y, r, b = np.floor(box).astype(int)
        roi = probs[cid + 1, y : max(y + 1, b), x : max(x + 1, r)]
        sem = float(roi.mean()) if roi.size else 0.0
        mirrored = max(
            (float(d["review_scores"][cid]) for d in mirror if overlap(box, d["box_xyxy"]) >= 0.55),
            default=0.0,
        )
        instance = max(
            (
                d["confidence"]
                for d in instances
                if d["class_id"] == cid and overlap(box, d["box_xyxy"]) >= 0.55
            ),
            default=0.0,
        )
        if sem < 0.24 and mirrored < 0.25 and instance < 0.35:
            continue
        if ov < 0.35 and any(
            d["class_id"] == cid and contained_fraction(box, d["box_xyxy"]) >= 0.70 for d in result
        ):
            continue
        info = classes[cid]
        updated = dict(
            class_id=cid,
            class_name=info["name"],
            label_zh=info["label_zh"],
            confidence=round(float(local[cid] * max(sem, mirrored, instance)) ** 0.5, 4),
            box_xyxy=box,
        )
        if ov >= 0.35:
            result[idx] = updated
        else:
            result.append(updated)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("selection", "validation", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original-train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--original-test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--crop-model", type=Path, default=MODEL_PATH)
    parser.add_argument("--pixel-gate", type=Path, default=GATE_PATH)
    parser.add_argument("--vote", type=float, default=0.60)
    args = parser.parse_args()
    selection = args.split == "selection"
    test = args.split == "test"
    root = args.original_test if test else args.original_train
    image_dir = root / ("XTest" if test else "XTrain")
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() == ".jpg")
    if not test:
        images = [p for p in images if scene_group(p.stem) in VAL_SCENES]
        if selection:
            images = [p for p in images if (int(p.stem[5:]) - 1) % 9 == 0]
    annotations = json.loads((PROJECT / "training_data/detection_labels.json").read_text(encoding="utf8"))
    gt_boxes = {k: v["labels"] for group in annotations["splits"].values() for k, v in group.items()}
    classes, remap = load_class_schema()
    names = [c["name"] for c in classes]
    model = UnifiedFoodAnalyzer(sem_size=640)
    gate = PrecisionFusion(model.sem_classes, args.pixel_gate)
    reviewer = CropReviewer(args.crop_model)
    policies = sorted({0.45, args.vote, 0.75}) if selection else (args.vote,)
    scores = {}
    details = {}
    for path in images:
        start = time.perf_counter()
        frame = imread_u(path)
        probs = model.semantic_probabilities(frame)
        primary, proposals = model.detection_candidates(frame)
        base, counted = fuse_det_and_sem(probs, primary, classes)
        instances, masks = gate.segmenter.predict(frame)
        refined = gate.refine(probs, base, instances, masks)
        confirmed = gate.confirm_instances(probs, counted, instances, masks)
        filtered = remove_contained_additions(counted, confirmed[len(counted) :], instances, masks)
        votes = reviewer.votes(frame, proposals)
        mirror = mirrored_proposals(model, frame)
        mirror_votes = reviewer.votes(frame, mirror)
        modes = {"previous": confirmed, "containment": filtered}
        for threshold in policies:
            modes[f"relabel_{threshold:.2f}"] = review_candidates(
                filtered, proposals, votes, model.det_classes, threshold, False
            )
            modes[f"review_{threshold:.2f}"] = review_candidates(
                filtered, proposals, votes, model.det_classes, threshold
            )
            modes[f"two_views_{threshold:.2f}"] = confirm_second_view(
                modes[f"relabel_{threshold:.2f}"], proposals, mirror, mirror_votes, threshold
            )
            modes[f"consensus_{threshold:.2f}"] = consensus_review(
                modes[f"relabel_{threshold:.2f}"],
                proposals,
                votes,
                mirror,
                instances,
                probs,
                model.det_classes,
                threshold,
            )
        for match in (0.60, 0.75, 0.85) if selection else (0.75,):
            modes[f"context_{match:.2f}"] = contextual_review(
                modes[f"relabel_{args.vote:.2f}"],
                proposals,
                votes,
                mirror,
                instances,
                model.det_classes,
                reviewer.profiles,
                match,
            )
        gt = remap[imread_u(root / ("yTest" if test else "yTrain") / (path.stem + ".png"))[:, :, 0]]
        for key, dets in modes.items():
            metric = scores.setdefault(key, Metrics())
            before = np.array([metric.tp, metric.fp, metric.fn, metric.exact])
            metric.add(refined, dets, gt, gt_boxes[path.name], time.perf_counter() - start)
            details.setdefault(path.name, {})[key] = (
                np.array([metric.tp, metric.fp, metric.fn, metric.exact]) - before
            ).tolist()
    result = {}
    for key, metric in scores.items():
        values = metric.result(names)
        result[key] = {k: values[k] for k in ("images", "food_miou", "exact", "tp", "fp", "fn")}
        print(key, result[key], flush=True)
    report = dict(
        split=args.split,
        results=result,
        per_image_columns=["tp", "fp", "fn", "exact_count"],
        per_image=details,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
