"""Prepare the original class-ID masks and train YOLO26n semantic segmentation."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DETECTION_DATA = PROJECT / "detection" / "dataset"
ORIG_TRAIN = PROJECT / "06-食物分割-训练集"
ORIG_TEST = PROJECT / "06-食物分割-测试集"
DATASET = HERE / "dataset"
RUNS = HERE / "runs"
NAME = "food_yolo26n_sem"
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg"}
IGNORE = 255


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def group(stem):
    return re.fullmatch(r"(\d+[a-z])\d*", stem)[1]


def prepare(original_train, original_test):
    import cv2
    import numpy as np
    from PIL import Image

    if DATASET.exists():
        for name in ("data.yaml", "manifest.json", "classes.json"):
            if not (DATASET / name).is_file():
                raise ValueError(f"Incomplete semantic dataset at {DATASET}")
        return DATASET / "data.yaml"

    split_manifest = DETECTION_DATA / "manifest.json"
    if not split_manifest.is_file():
        raise FileNotFoundError("Run detection/food_detector.py prepare before preparing semantic masks.")
    prior = json.loads(split_manifest.read_text(encoding="utf-8"))
    food_names = prior["class_names"]
    with (PROJECT / "training_data" / "classes.csv").open(newline="", encoding="utf-8-sig") as table:
        source_classes = {item["_class"]: (int(item["_id"]), item["_name"]) for item in csv.DictReader(table)}
    names = ["background", *food_names]
    classes = [{"id": i, "name": name, "display": source_classes[name][1], "original_id": source_classes[name][0]}
               for i, name in enumerate(names)]
    assert len(names) == len(set(names)) == 32 and classes[0]["original_id"] == 0
    remap = np.full(256, IGNORE, dtype=np.uint8)
    # The food task treats the background, tray, cutlery and other tableware alike.
    remap[:5] = 0
    for entry in classes:
        remap[entry["original_id"]] = entry["id"]

    sources = {split: sorted(
        file for file in (DETECTION_DATA / "images" / split).iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ) for split in SPLITS}
    move_to_train = [file for file in sources["val"] if group(file.stem) == "3001a"]
    sources["val"] = [file for file in sources["val"] if group(file.stem) != "3001a"]
    sources["train"] = sorted([*sources["train"], *move_to_train])
    group_sets = {split: {group(item.stem) for item in items} for split, items in sources.items()}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        assert group_sets[left].isdisjoint(group_sets[right])
    assert [len(sources[split]) for split in SPLITS] == [730, 438, 8]
    source_ids = {value[0] for value in source_classes.values()}

    with TemporaryDirectory(prefix="mask-stage-", dir=HERE) as temp:
        target = Path(temp) / "dataset"
        metadata = {"splits": {}, "original_rgb_channels_identical": True,
                    "ignore_index": IGNORE, "hardlinked_images": 0,
                    "moved_from_val_to_train": [item.name for item in move_to_train],
                    "jelly_masks_repaired": 0, "jelly_pixels_ignored": 0}
        for split, files in sources.items():
            image_dir = target / "images" / split
            mask_dir = target / "masks" / split
            image_dir.mkdir(parents=True)
            mask_dir.mkdir(parents=True)
            counts = Counter()
            for source in files:
                images_mask = (original_test / "yTest" if split == "test" else original_train / "yTrain") / f"{source.stem}.png"
                with Image.open(source) as photo, Image.open(images_mask) as raw_mask:
                    if photo.size != raw_mask.size or raw_mask.mode != "RGB":
                        raise ValueError(f"Image/mask size or type mismatch: {source.name}")
                    rgb = np.asarray(raw_mask)
                if not np.all(rgb == rgb[:, :, :1]):
                    raise ValueError(f"RGB classes differ between channels: {images_mask.name}")
                ids = rgb[:, :, 0]
                if not set(map(int, np.unique(ids))) <= source_ids:
                    raise ValueError(f"Unknown class ID in {images_mask.name}")
                mask = remap[ids].copy()
                if split != "test" and group(source.stem) == "8007a":
                    jelly = np.uint8(ids == source_classes["jelly"][0])
                    total, components, stats, _ = cv2.connectedComponentsWithStats(jelly, connectivity=8)
                    if total > 2:
                        largest = int(stats[1:, cv2.CC_STAT_AREA].argmax()) + 1
                        contaminated = jelly.astype(bool) & (components != largest)
                        mask[contaminated] = IGNORE
                        metadata["jelly_masks_repaired"] += 1
                        metadata["jelly_pixels_ignored"] += int(contaminated.sum())
                try:
                    os.link(source, image_dir / source.name)
                except OSError:
                    shutil.copy2(source, image_dir / source.name)
                else:
                    metadata["hardlinked_images"] += 1
                Image.fromarray(mask).save(mask_dir / f"{source.stem}.png")
                present, pixels = np.unique(mask, return_counts=True)
                counts.update({str(int(key)): int(value) for key, value in zip(present, pixels)})
            metadata["splits"][split] = {
                "images": len(files), "scene_groups": sorted(group_sets[split]), "class_pixels": counts,
                "present_classes": [name for i, name in enumerate(names) if counts[str(i)]],
                "absent_classes": [name for i, name in enumerate(names) if not counts[str(i)]],
            }
            print(split, len(files), "images", len(metadata["splits"][split]["present_classes"]), "classes")
        assert not metadata["splits"]["train"]["absent_classes"]
        write_json(target / "classes.json", classes)
        write_json(target / "manifest.json", metadata)
        write_json(target / "data.yaml", {
            "masks_dir": "masks",
            **{split: f"images/{split}" for split in SPLITS}, "names": names,
        })
        target.rename(DATASET)
    print("Jelly labeled pixels ignored in", metadata["jelly_masks_repaired"], "masks")
    return DATASET / "data.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=HERE / "model" / "yolo26n-sem.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto")
    parser.add_argument("--original-train", type=Path, default=ORIG_TRAIN)
    parser.add_argument("--original-test", type=Path, default=ORIG_TEST)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    data = prepare(args.original_train, args.original_test)
    if args.prepare_only:
        return
    if args.epochs < 1 or args.batch < 1:
        parser.error("Epochs and batch size must be positive.")
    if not args.weights.is_file():
        parser.error(f"Model initialization file does not exist: {args.weights}")
    if (RUNS / args.name).exists():
        parser.error(f"Output already exists: {RUNS / args.name}")

    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(PROJECT / "detection" / ".cache" / "ultralytics")
    os.environ["MPLCONFIGDIR"] = str(PROJECT / "detection" / ".cache" / "matplotlib")
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    import torch
    from ultralytics import YOLO

    device = 0 if args.device == "auto" and torch.cuda.is_available() else "cpu"
    print("Device:", torch.cuda.get_device_name(0) if device == 0 else "CPU")
    model = YOLO(str(args.weights.resolve()), task="semantic")
    model.train(
        data=str(data), project=str(RUNS), name=args.name, device=device,
        epochs=args.epochs, imgsz=416, batch=args.batch, workers=0, amp=device == 0,
        cache="ram", pretrained=True, optimizer="auto", patience=15, seed=42, deterministic=False,
        cls_pw=0.5, mosaic=0, mixup=0, cutmix=0, degrees=0, fliplr=0, flipud=0,
        translate=0.035, scale=0.065, hsv_h=0.01, hsv_s=0.10, hsv_v=0.15,
        save=True, save_period=-1, plots=False, val=True, exist_ok=False,
    )
    print("Best checkpoint:", model.trainer.best)


if __name__ == "__main__":
    main()
