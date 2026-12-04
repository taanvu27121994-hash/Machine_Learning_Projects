"""Train a rotation-invariant crop classifier on the v2 training scenes."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tools"))
sys.path.insert(0, str(PROJECT / "pipeline"))
from crop_review import crop_features, MODEL_PATH
from prepare_enhanced_datasets import (
    DEFAULT_TRAIN,
    TRAIN_SCENES,
    scene_group,
    load_class_schema,
    clean_mask_and_repair,
    mask_to_yolo_det_and_seg,
)
from run_full_pipeline import imread_u


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-train", type=Path, default=DEFAULT_TRAIN, help="含 XTrain 和 yTrain 的原始训练集目录")
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    annotations = json.loads((PROJECT / "training_data/detection_labels.json").read_text(encoding="utf8"))
    records = {name: data for split in annotations["splits"].values() for name, data in split.items()}
    classes, remap = load_class_schema()
    assert annotations["class_names"] == [entry["name"] for entry in classes[1:32]]
    rng = np.random.default_rng(31)
    rows, labels = [], []
    scene_counts = {scene: np.zeros(31, dtype=int) for scene in sorted(TRAIN_SCENES)}
    scene_images = dict.fromkeys(scene_counts, 0)
    for path in sorted(p for p in (args.original_train / "XTrain").iterdir() if p.suffix.lower() == ".jpg"):
        if scene_group(path.stem) not in TRAIN_SCENES:
            continue
        frame = imread_u(path)
        raw = imread_u(args.original_train / "yTrain" / (path.stem + ".png"))[:, :, 0]
        h, w = raw.shape
        if path.name in records:
            lines = records[path.name]["labels"]
        else:
            _, mask = clean_mask_and_repair(raw, remap, path.stem, False)
            lines, _ = mask_to_yolo_det_and_seg(mask)
        scene = scene_group(path.stem)
        present = sorted({int(line.split()[0]) for line in lines})
        scene_counts[scene][present] += 1
        scene_images[scene] += 1
        for line in lines:
            cid, x, y, bw, bh = map(float, line.split())
            box = np.array([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
            if min(bw * w, bh * h) < 5:
                continue
            jitter = rng.uniform(-0.12, 0.12, 4) * np.array([bw * w, bh * h, bw * w, bh * h])
            for region in (box, box + jitter):
                feat = crop_features(frame, region)
                if feat is not None:
                    rows.append(feat)
                    labels.append(int(cid))
        for _ in range(4):
            bw, bh = rng.integers(16, 66, size=2)
            x, y = rng.integers(0, [w - bw, h - bh])
            food = remap[raw[y : y + bh, x : x + bw]]
            if np.mean((food >= 1) & (food <= 31)) < 0.02:
                rows.append(crop_features(frame, [x, y, x + bw, y + bh]))
                labels.append(31)
    cv2.setRNGSeed(31)
    forest = cv2.ml.RTrees_create()
    forest.setMaxDepth(14)
    forest.setMinSampleCount(5)
    forest.setActiveVarCount(18)
    forest.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 80, 0))
    forest.train(np.stack(rows), cv2.ml.ROW_SAMPLE, np.asarray(labels, np.int32))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    storage = cv2.FileStorage("forest.xml", cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY)
    forest.write(storage, "crop_forest")
    profiles = np.stack([counts >= 0.20 * scene_images[scene] for scene, counts in scene_counts.items()])
    storage.write("menu_profiles", np.unique(profiles, axis=0).astype(np.uint8))
    with TemporaryDirectory(dir=args.output.parent) as folder:
        tmp = Path(folder) / "crop.xml"
        tmp.write_text(storage.releaseAndGetString(), encoding="utf8")
        tmp.replace(args.output)
    print(
        "train crops including background:",
        len(rows),
        "per class:",
        np.bincount(labels, minlength=32).tolist(),
    )


if __name__ == "__main__":
    main()
