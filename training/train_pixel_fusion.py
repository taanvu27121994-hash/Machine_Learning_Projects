"""Fit the instance/semantic disagreement classifier on original v2 TRAIN scenes only."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tools"))
sys.path.insert(0, str(PROJECT / "pipeline"))
from prepare_enhanced_datasets import (
    DEFAULT_TRAIN,
    TRAIN_SCENES,
    load_class_schema,
    clean_mask_and_repair,
)
from run_full_pipeline import UnifiedFoodAnalyzer, imread_u, fuse_det_and_sem
from precision_fusion import InstanceSegmenter, disagreement_features, GATE_PATH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-train", type=Path, default=DEFAULT_TRAIN, help="含 XTrain 和 yTrain 的原始训练集目录")
    parser.add_argument("--output", type=Path, default=GATE_PATH)
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    analyzer = UnifiedFoodAnalyzer(sem_size=640)
    segmenter = InstanceSegmenter()
    classes, remap = load_class_schema()
    ids = {c["name"]: c["id"] for c in classes}
    rows, targets = [], []
    image_paths = sorted(p for p in (args.original_train / "XTrain").iterdir() if p.suffix.lower() == ".jpg")
    for scene in sorted(TRAIN_SCENES):
        # Neighbouring images are transformations of the same scene. Cover the series evenly.
        for path in [p for p in image_paths if p.stem.startswith(scene)][::4]:
            frame = imread_u(path)
            raw = imread_u(args.original_train / "yTrain" / (path.stem + ".png"))[:, :, 0]
            gt, _ = clean_mask_and_repair(raw, remap, path.stem, is_test=False)
            probs = analyzer.semantic_probabilities(frame)
            base, _ = fuse_det_and_sem(probs, analyzer._run_det(frame), classes)
            instances, masks = segmenter.predict(frame)
            coord, candidate, features = disagreement_features(probs, base, instances, masks, ids)
            truth = gt[coord]
            usable = np.flatnonzero((truth == candidate) | (truth == base[coord]))
            if usable.size:
                chosen = rng.choice(usable, min(1500, usable.size), replace=False)
                rows.append(features[chosen])
                targets.append((candidate[chosen] == truth[chosen]).astype(np.int32))
        print(scene, sum(len(y) for y in targets), flush=True)
    cv2.setRNGSeed(42)
    gate = cv2.ml.RTrees_create()
    gate.setMaxDepth(8)
    gate.setMinSampleCount(64)
    gate.setActiveVarCount(4)
    gate.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 32, 0))
    gate.train(np.concatenate(rows), cv2.ml.ROW_SAMPLE, np.concatenate(targets))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    storage = cv2.FileStorage("gate.xml", cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY)
    gate.write(storage, "gate")
    with TemporaryDirectory(dir=args.output.parent) as folder:
        new_model = Path(folder) / "gate.xml"
        new_model.write_text(storage.releaseAndGetString(), encoding="utf8")
        new_model.replace(args.output)
    print(args.output, "pixels", sum(len(y) for y in targets), flush=True)


if __name__ == "__main__":
    main()
