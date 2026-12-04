"""Build cleaned, leakage-free, Copy-Paste augmented datasets for:
1) 34-class YOLO26n-sem (0=background, 1..31=foods, 32=tray, 33=cutlery, 255=ignore)
2) 31-class YOLO26n detection
3) 31-class YOLO26n-seg instance segmentation (polygons derived directly from masks)

Key fixes over baseline:
- Includes the 17th training scene (2003a) omitted by baseline detection_labels.json.
- Enforces strict scene-disjoint train/val splits (fixes 3001a train/val leakage).
- Cleans <12px mask specks (and 8007a stray jelly pixels) as IGNORE=255.
- Extracts unclipped food patches from clean frames and synthesizes Copy-Paste trays
  with mirrored/rotated layouts and soft alpha feathering, heavily oversampling
  rare classes (cucumber, tomato, tartaresauce, margarine, vanillayogurt, etc.).
- Generates synthetic validation trays on unseen val host trays so val monitors all 31 food classes.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN = PROJECT.parent / "06-食物分割-训练集"
DEFAULT_TEST = PROJECT.parent / "06-食物分割-测试集"
OUT_ROOT = PROJECT / "datasets_v2"
IGNORE = 255

# Keep 0..31 identical to semantic/model/classes.json for apples-to-apples food mIoU comparison,
# and append 32=tray, 33=cutlery for Homography & tableware separation.
EXTRA_CLASSES = [
    {"id": 32, "name": "tray", "display": "Tray", "original_id": 1, "label_zh": "餐盘", "color_rgb": [128, 128, 128]},
    {"id": 33, "name": "cutlery", "display": "Cutlery", "original_id": 2, "label_zh": "餐具", "color_rgb": [200, 200, 200]},
]

TRAIN_SCENES = {"1006a", "2003a", "3001a", "4001a", "5007a", "5011a", "6001a", "7004a", "8001a", "8005a", "8007a"}
VAL_SCENES = {"1001a", "2001a", "4002a", "5001a", "6010a", "7001a"}

# Oversampling targets for Copy-Paste patch bank (food names)
RARE_PRIORITY_WEIGHTS = {
    "tomato": 10.0,
    "cucumber": 10.0,
    "bean": 8.0,
    "ham": 7.0,
    "leaf": 7.0,
    "cannedfruit": 7.0,
    "applejuice": 7.0,
    "tartaresauce": 9.0,
    "margarine": 8.0,
    "vanillayogurt": 8.0,
    "milk": 6.0,
    "roastlamb": 6.0,
    "gravy": 5.0,
    "bakedfish": 6.0,
    "sidesalad": 6.0,
    "lemonsponge": 5.0,
    "orangejuice": 4.0,
    "custard": 4.0,
    "jelly": 3.5,
    "jacketpotato": 3.0,
    "creamedpotato": 3.0,
    "bread": 2.5,
    "boiledrice": 2.5,
    "spinachandpumpkinrisotto": 2.5,
    "beefmexicanmeatballs": 2.5,
    "beeftomatocasserole": 2.0,
    "sandwich": 2.0,
    "soup": 1.5,
    "water": 1.5,
    "zucchini": 1.0,
    "pumpkin": 1.0,
}


def scene_group(stem: str) -> str:
    m = re.match(r"^(\d+[a-z])", stem)
    if not m:
        raise ValueError(f"Unexpected filename stem: {stem}")
    return m.group(1)


def imread_unicode(path: Path, flags: int) -> np.ndarray:
    arr = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(arr, flags)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def imwrite_unicode(path: Path, img: np.ndarray) -> None:
    ext = path.suffix.lower()
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in {".jpg", ".jpeg"} else [])
    if not ok:
        raise OSError(f"Failed to encode: {path}")
    path.write_bytes(buf.tobytes())


def load_class_schema() -> tuple[list[dict], np.ndarray]:
    base_sem = json.loads((PROJECT / "semantic" / "model" / "classes.json").read_text(encoding="utf-8"))
    with (PROJECT / "training_data" / "classes.csv").open(newline="", encoding="utf-8-sig") as f:
        csv_map = {row["_class"]: (int(row["_id"]), row["_name"]) for row in csv.DictReader(f)}

    classes_34 = [*base_sem, *EXTRA_CLASSES]
    assert [c["id"] for c in classes_34] == list(range(34))

    remap = np.full(256, IGNORE, dtype=np.uint8)
    # 0=background, 3,4,5,6... unused tableware/empty labels map to 0 unless explicitly in classes_34
    remap[0] = 0
    remap[3] = 0
    remap[4] = 0
    for entry in classes_34:
        orig = entry["original_id"] if "original_id" in entry else csv_map[entry["name"]][0]
        remap[orig] = entry["id"]
    return classes_34, remap


def clean_mask_and_repair(raw_ids: np.ndarray, remap: np.ndarray, stem: str, is_test: bool, min_cc_area: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Return (sem_mask_with_ignore_for_training, clean_sem_mask_without_ignore_for_labels)."""
    mapped = remap[raw_ids].copy()
    clean = mapped.copy()

    # Repair 8007a stray jelly speckles (matching original train_semantic.py)
    if not is_test and scene_group(stem) == "8007a":
        jelly_id = 26  # jelly
        jelly_bin = (mapped == jelly_id).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(jelly_bin, connectivity=8)
        if n > 2:
            largest = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
            contaminated = jelly_bin.astype(bool) & (labels != largest)
            mapped[contaminated] = IGNORE
            clean[contaminated] = 0

    if not is_test:
        # Mark tiny disconnected mask artifacts (< min_cc_area) as IGNORE in training mask, and 0 in clean label mask
        for cid in range(1, 34):
            bin_m = (clean == cid).astype(np.uint8)
            if not np.any(bin_m):
                continue
            n, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < min_cc_area:
                    tiny = labels == i
                    mapped[tiny] = IGNORE
                    clean[tiny] = 0
    return mapped, clean


def is_unclipped(clean_mask: np.ndarray) -> bool:
    border = np.concatenate([clean_mask[0, :], clean_mask[-1, :], clean_mask[:, 0], clean_mask[:, -1]])
    return bool(np.all(border == 0))


def mask_to_yolo_det_and_seg(clean_mask: np.ndarray, min_area: int = 15, merge_dist: int = 24) -> tuple[list[str], list[str]]:
    """Extract 31-class YOLO detection boxes and instance segmentation polygons from clean_mask (ids 1..31)."""
    h, w = clean_mask.shape
    det_lines: list[str] = []
    seg_lines: list[str] = []

    for sem_id in range(1, 32):
        det_cls = sem_id - 1  # 0..30
        bin_m = (clean_mask == sem_id).astype(np.uint8)
        if int(bin_m.sum()) < min_area:
            continue

        # 1) Instance segmentation polygons: one polygon per connected component >= min_area
        n, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
        valid_boxes = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            comp = (labels == i).astype(np.uint8)
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            peri = cv2.arcLength(cnt, True)
            eps = max(0.8, 0.004 * peri)
            approx = cv2.approxPolyDP(cnt, eps, True)
            if len(approx) < 3:
                approx = cnt
            if len(approx) >= 3:
                pts = approx.reshape(-1, 2).astype(np.float32)
                pts[:, 0] = np.clip(pts[:, 0] / w, 0.0, 1.0)
                pts[:, 1] = np.clip(pts[:, 1] / h, 0.0, 1.0)
                coords = " ".join(f"{px:.6f} {py:.6f}" for px, py in pts)
                seg_lines.append(f"{det_cls} {coords}")

            x, y, bw, bh = [int(v) for v in stats[i, :4]]
            valid_boxes.append([x, y, x + bw, y + bh])

        if not valid_boxes:
            continue

        # 2) Detection boxes: merge components within `merge_dist` px (e.g. roastlamb split by gravy, two adjacent tomatoes)
        #    while keeping distant pasted instances (> merge_dist) as separate boxes!
        merged = list(valid_boxes)
        changed = True
        while changed:
            changed = False
            out = []
            used = [False] * len(merged)
            for i in range(len(merged)):
                if used[i]:
                    continue
                cur = list(merged[i])
                used[i] = True
                for j in range(i + 1, len(merged)):
                    if used[j]:
                        continue
                    b = merged[j]
                    dx = max(0, max(cur[0], b[0]) - min(cur[2], b[2]))
                    dy = max(0, max(cur[1], b[1]) - min(cur[3], b[3]))
                    if dx <= merge_dist and dy <= merge_dist:
                        cur = [min(cur[0], b[0]), min(cur[1], b[1]), max(cur[2], b[2]), max(cur[3], b[3])]
                        used[j] = True
                        changed = True
                out.append(cur)
            merged = out

        for x1, y1, x2, y2 in merged:
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            xc = (x1 + x2) / (2.0 * w)
            yc = (y1 + y2) / (2.0 * h)
            if bw > 0.005 and bh > 0.005:
                det_lines.append(f"{det_cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    return det_lines, seg_lines


def build_patch_bank(clean_records: list[dict], classes_34: list[dict]) -> dict[str, list[dict]]:
    """Extract clean food patches (both single-class and coupled clusters) from unclipped images."""
    id_to_name = {c["id"]: c["name"] for c in classes_34}
    bank: dict[str, list[dict]] = defaultdict(list)

    for rec in clean_records:
        if not rec["unclipped"]:
            continue
        img = rec["img"]
        mask = rec["clean_mask"]

        # Single-class component patches (food ids 1..31) extracted per connected component to avoid multi-part empty boxes
        for sem_id in range(1, 32):
            cname = id_to_name[sem_id]
            bin_m = (mask == sem_id).astype(np.uint8)
            if int(bin_m.sum()) < 25:
                continue
            n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
            for i_cc in range(1, n_cc):
                if int(cc_stats[i_cc, cv2.CC_STAT_AREA]) < 25:
                    continue
                x1 = int(cc_stats[i_cc, cv2.CC_STAT_LEFT])
                y1 = int(cc_stats[i_cc, cv2.CC_STAT_TOP])
                x2 = x1 + int(cc_stats[i_cc, cv2.CC_STAT_WIDTH])
                y2 = y1 + int(cc_stats[i_cc, cv2.CC_STAT_HEIGHT])
                pad = 2
                x1p, y1p = max(0, x1 - pad), max(0, y1 - pad)
                x2p, y2p = min(img.shape[1], x2 + pad), min(img.shape[0], y2 + pad)
                patch_img = img[y1p:y2p, x1p:x2p].copy()
                patch_mask = np.where(cc_labels[y1p:y2p, x1p:x2p] == i_cc, sem_id, 0).astype(np.uint8)
                bank[cname].append({
                    "img": patch_img,
                    "mask": patch_mask,
                    "classes": {cname},
                    "source_scene": rec["scene"],
                })

        # Coupled clusters for heavy overlap scenes (3001a salad cluster, roastlamb+gravy)
        if rec["scene"] == "3001a":
            cluster_ids = {3, 4, 5, 6, 7}  # ham, bean, cucumber, leaf, tomato
            cm = np.isin(mask, list(cluster_ids)).astype(np.uint8)
            if np.any(cm):
                ys, xs = np.where(cm > 0)
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                patch_img = img[y1:y2, x1:x2].copy()
                patch_mask = np.where(np.isin(mask[y1:y2, x1:x2], list(cluster_ids)), mask[y1:y2, x1:x2], 0).astype(np.uint8)
                bank["__cluster_3001a__"].append({
                    "img": patch_img, "mask": patch_mask,
                    "classes": {id_to_name[i] for i in cluster_ids},
                    "source_scene": rec["scene"],
                })
        if rec["scene"] in {"1006a", "1001a"}:
            cluster_ids = {1, 12}  # roastlamb + gravy
            cm = np.isin(mask, list(cluster_ids)).astype(np.uint8)
            if np.any(cm):
                ys, xs = np.where(cm > 0)
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
                patch_img = img[y1:y2, x1:x2].copy()
                patch_mask = np.where(np.isin(mask[y1:y2, x1:x2], list(cluster_ids)), mask[y1:y2, x1:x2], 0).astype(np.uint8)
                bank["__cluster_lamb_gravy__"].append({
                    "img": patch_img, "mask": patch_mask,
                    "classes": {"roastlamb", "gravy"},
                    "source_scene": rec["scene"],
                })
    return bank


def transform_patch(patch_img: np.ndarray, patch_mask: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    img, m = patch_img, patch_mask
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
        m = cv2.flip(m, 1)
    if rng.random() < 0.35:
        img = cv2.flip(img, 0)
        m = cv2.flip(m, 0)

    angle = rng.uniform(-35.0, 35.0)
    scale = rng.uniform(0.85, 1.18)
    h, w = img.shape[:2]
    # Expand canvas slightly so rotated patch isn't clipped
    diag = int(np.ceil(np.hypot(w, h) * scale)) + 4
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[0, 2] += (diag - w) / 2.0
    M[1, 2] += (diag - h) / 2.0
    r_img = cv2.warpAffine(img, M, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    r_m = cv2.warpAffine(m, M, (diag, diag), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    ys, xs = np.where(r_m > 0)
    if len(xs) == 0:
        return patch_img, patch_mask
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    r_img = r_img[y1:y2, x1:x2]
    r_m = r_m[y1:y2, x1:x2]

    # Mild brightness/contrast jitter to prevent pasting boundary artifacts
    alpha = rng.uniform(0.88, 1.12)
    beta = rng.uniform(-10.0, 10.0)
    r_img = np.clip(r_img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return r_img, r_m


def synthesize_tray(
    host: dict,
    patch_bank: dict[str, list[dict]],
    class_choices: list[str],
    class_weights: list[float],
    rng: random.Random,
    num_pastes: int,
) -> tuple[np.ndarray, np.ndarray]:
    img = host["img"].copy()
    mask = host["clean_mask"].copy()
    h, w = img.shape[:2]

    # Mirror host tray 50% of the time so left/right plate swaps (like 7010a, 5006a) are well covered
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
        mask = cv2.flip(mask, 1)
    if rng.random() < 0.25:
        img = cv2.flip(img, 0)
        mask = cv2.flip(mask, 0)

    # Subtle host brightness variation
    h_alpha = rng.uniform(0.90, 1.12)
    h_beta = rng.uniform(-8.0, 12.0)
    img = np.clip(img.astype(np.float32) * h_alpha + h_beta, 0, 255).astype(np.uint8)

    # Identify tray coordinates for smart placement
    tray_ys, tray_xs = np.where(mask == 32)
    if len(tray_xs) < 200:
        return img, mask

    for _ in range(num_pastes):
        chosen_key = rng.choices(class_choices, weights=class_weights, k=1)[0]
        candidates = patch_bank.get(chosen_key)
        if not candidates:
            continue
        donor = rng.choice(candidates)
        p_img, p_mask = transform_patch(donor["img"], donor["mask"], rng)
        ph, pw = p_img.shape[:2]
        if ph >= h - 8 or pw >= w - 8 or int((p_mask > 0).sum()) < 15:
            continue

        placed = False
        for _attempt in range(30):
            idx = rng.randrange(len(tray_xs))
            cx, cy = int(tray_xs[idx]), int(tray_ys[idx])
            x1 = max(2, min(w - pw - 2, cx - pw // 2))
            y1 = max(2, min(h - ph - 2, cy - ph // 2))
            x2, y2 = x1 + pw, y1 + ph

            roi_mask = mask[y1:y2, x1:x2]
            fg_p = p_mask > 0
            # Require at least 80% of patch to land inside tray/background (minimal overlap onto cutlery or existing food)
            overlap_food = int(np.sum(fg_p & ((roi_mask >= 1) & (roi_mask <= 31))))
            overlap_cutlery = int(np.sum(fg_p & (roi_mask == 33)))
            inside_tray = int(np.sum(fg_p & (roi_mask == 32)))
            fg_area = int(np.sum(fg_p))
            # Allow occasional small overlap (up to 18%) to simulate partial occlusion like 7010a,
            # while normally avoiding overwriting existing food.
            max_allowed_ov = int(0.18 * fg_area) if rng.random() < 0.2 else int(0.03 * fg_area)
            if inside_tray >= int(0.75 * fg_area) and (overlap_food + overlap_cutlery) <= max_allowed_ov:
                # Soft alpha blend at edge (1.5 px)
                alpha_mask = cv2.GaussianBlur(fg_p.astype(np.float32), (3, 3), 0.75)
                alpha_mask = np.where(fg_p, np.maximum(alpha_mask, 0.78), 0.0)[..., None]
                roi_img = img[y1:y2, x1:x2].astype(np.float32)
                blended = roi_img * (1.0 - alpha_mask) + p_img.astype(np.float32) * alpha_mask
                img[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
                roi_mask[fg_p] = p_mask[fg_p]
                placed = True
                break
        if not placed:
            continue

    return img, mask


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def save_sample(
    out_sem: Path,
    out_det: Path,
    out_seg: Path,
    split: str,
    stem: str,
    img: np.ndarray,
    sem_mask_train: np.ndarray,
    clean_mask: np.ndarray,
    src_img_path: Path | None = None,
) -> dict:
    # 1. Image
    img_name = f"{stem}.jpg"
    for base in (out_sem, out_det, out_seg):
        dst_img = base / "images" / split / img_name
        if src_img_path is not None and src_img_path.suffix.lower() in {".jpg", ".jpeg"}:
            link_or_copy(src_img_path, dst_img)
        else:
            imwrite_unicode(dst_img, img)

    # 2. Semantic PNG mask (single-channel uint8)
    imwrite_unicode(out_sem / "masks" / split / f"{stem}.png", sem_mask_train.astype(np.uint8))

    # 3. Detection + Instance Seg labels
    det_lines, seg_lines = mask_to_yolo_det_and_seg(clean_mask)
    (out_det / "labels" / split / f"{stem}.txt").write_text("\n".join(det_lines) + ("\n" if det_lines else ""), encoding="ascii")
    (out_seg / "labels" / split / f"{stem}.txt").write_text("\n".join(seg_lines) + ("\n" if seg_lines else ""), encoding="ascii")

    # Stats
    vals, cnts = np.unique(clean_mask, return_counts=True)
    return {
        "px": {int(v): int(c) for v, c in zip(vals, cnts)},
        "det_boxes": len(det_lines),
        "seg_polys": len(seg_lines),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--original-test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--output", type=Path, default=OUT_ROOT)
    parser.add_argument("--synth-train", type=int, default=420)
    parser.add_argument("--synth-val", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output.exists():
        if not args.overwrite:
            raise FileExistsError(f"{args.output} already exists. Pass --overwrite to rebuild.")
        shutil.rmtree(args.output)

    rng = random.Random(args.seed)
    classes_34, remap = load_class_schema()
    food_names_31 = [c["name"] for c in classes_34[1:32]]
    sem_names_34 = [c["name"] for c in classes_34]

    out_sem = args.output / "semantic_34"
    out_det = args.output / "detection_31"
    out_seg = args.output / "instance_seg_31"
    for base in (out_sem, out_det, out_seg):
        for split in ("train", "val", "test"):
            (base / "images" / split).mkdir(parents=True, exist_ok=True)
            if base is out_sem:
                (base / "masks" / split).mkdir(parents=True, exist_ok=True)
            else:
                (base / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_records: list[dict] = []
    val_records: list[dict] = []
    stats_summary = {"train": Counter(), "val": Counter(), "test": Counter()}

    # 1. Process all 1241 training/val images
    x_train_dir = args.original_train / "XTrain"
    y_train_dir = args.original_train / "yTrain"
    for img_path in sorted(x_train_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        stem = img_path.stem
        grp = scene_group(stem)
        split = "train" if grp in TRAIN_SCENES else ("val" if grp in VAL_SCENES else None)
        if split is None:
            raise ValueError(f"Unassigned scene group: {grp} for {stem}")
        img = imread_unicode(img_path, cv2.IMREAD_COLOR)
        raw_mask = imread_unicode(y_train_dir / f"{stem}.png", cv2.IMREAD_UNCHANGED)
        ids = raw_mask[:, :, 0] if raw_mask.ndim == 3 else raw_mask
        sem_train, clean_mask = clean_mask_and_repair(ids, remap, stem, is_test=False)

        info = save_sample(out_sem, out_det, out_seg, split, stem, img, sem_train, clean_mask, src_img_path=img_path)
        stats_summary[split]["real_images"] += 1
        stats_summary[split]["det_boxes"] += info["det_boxes"]
        stats_summary[split]["seg_polys"] += info["seg_polys"]

        rec = {
            "stem": stem,
            "scene": grp,
            "img": img,
            "clean_mask": clean_mask,
            "unclipped": is_unclipped(clean_mask),
        }
        if split == "train":
            train_records.append(rec)
        else:
            val_records.append(rec)

    # 2. Process 8 unseen official test images
    x_test_dir = args.original_test / "XTest"
    y_test_dir = args.original_test / "yTest"
    for img_path in sorted(x_test_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        stem = img_path.stem
        img = imread_unicode(img_path, cv2.IMREAD_COLOR)
        raw_mask = imread_unicode(y_test_dir / f"{stem}.png", cv2.IMREAD_UNCHANGED)
        ids = raw_mask[:, :, 0] if raw_mask.ndim == 3 else raw_mask
        sem_test, clean_mask = clean_mask_and_repair(ids, remap, stem, is_test=True)
        info = save_sample(out_sem, out_det, out_seg, "test", stem, img, sem_test, clean_mask, src_img_path=img_path)
        stats_summary["test"]["real_images"] += 1
        stats_summary["test"]["det_boxes"] += info["det_boxes"]
        stats_summary["test"]["seg_polys"] += info["seg_polys"]

    # 3. Copy-Paste synthesis for TRAIN (strictly using TRAIN scenes only!)
    train_bank = build_patch_bank(train_records, classes_34)
    # Also add coupled clusters into choice pool
    train_choices = [k for k in train_bank.keys()]
    train_weights = [
        8.0 if k.startswith("__cluster_") else RARE_PRIORITY_WEIGHTS.get(k, 1.0)
        for k in train_choices
    ]
    unclipped_train_hosts = [r for r in train_records if r["unclipped"]]
    # Give 5007a (sparse tray) extra weight as host so more free tray area is available
    host_weights_train = [2.5 if r["scene"] == "5007a" else 1.0 for r in unclipped_train_hosts]

    preview_cells = []
    for i in range(args.synth_train):
        host = rng.choices(unclipped_train_hosts, weights=host_weights_train, k=1)[0]
        n_pastes = rng.randint(3, 6)
        s_img, s_mask = synthesize_tray(host, train_bank, train_choices, train_weights, rng, n_pastes)
        stem = f"synth_tr_{i:04d}"
        info = save_sample(out_sem, out_det, out_seg, "train", stem, s_img, s_mask, s_mask, src_img_path=None)
        stats_summary["train"]["synth_images"] += 1
        stats_summary["train"]["det_boxes"] += info["det_boxes"]
        stats_summary["train"]["seg_polys"] += info["seg_polys"]
        if len(preview_cells) < 6:
            preview_cells.append((stem, s_img, s_mask))

    # 4. Copy-Paste synthesis for VAL:
    #    Paste rare items onto UNSEEN VAL tray hosts (1001a, 2001a, 4002a, 5001a, 6010a, 7001a)
    #    so val evaluates all 31 food classes during early stopping without reusing 3001a tray layout!
    val_bank = build_patch_bank(val_records, classes_34)
    # Inject rare 3001a & train-only classes into val patch pool (transformed & recolored on unseen val trays)
    rare_inject_keys = [
        "ham", "bean", "cucumber", "leaf", "tomato", "cannedfruit", "applejuice",
        "__cluster_3001a__", "bakedfish", "tartaresauce", "lemonsponge", "margarine", "vanillayogurt",
    ]
    for k in rare_inject_keys:
        if k in train_bank and k not in val_bank:
            val_bank[k] = train_bank[k]
    val_choices = list(val_bank.keys())
    val_weights = [
        10.0 if k in {"cucumber", "tomato", "tartaresauce", "margarine", "vanillayogurt", "ham", "bean", "leaf", "cannedfruit", "applejuice", "__cluster_3001a__"}
        else 1.5
        for k in val_choices
    ]
    unclipped_val_hosts = [r for r in val_records if r["unclipped"]]
    for i in range(args.synth_val):
        host = rng.choice(unclipped_val_hosts)
        n_pastes = rng.randint(3, 5)
        s_img, s_mask = synthesize_tray(host, val_bank, val_choices, val_weights, rng, n_pastes)
        stem = f"synth_va_{i:04d}"
        info = save_sample(out_sem, out_det, out_seg, "val", stem, s_img, s_mask, s_mask, src_img_path=None)
        stats_summary["val"]["synth_images"] += 1
        stats_summary["val"]["det_boxes"] += info["det_boxes"]
        stats_summary["val"]["seg_polys"] += info["seg_polys"]

    # 5. Write data.yaml & metadata manifests
    (out_sem / "classes.json").write_text(json.dumps(classes_34, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_sem / "data.yaml").write_text(
        json.dumps({"masks_dir": "masks", "train": "images/train", "val": "images/val", "test": "images/test", "names": sem_names_34}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for base in (out_det, out_seg):
        (base / "data.yaml").write_text(
            json.dumps({"train": "images/train", "val": "images/val", "test": "images/test", "names": food_names_31}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    (args.output / "manifest.json").write_text(
        json.dumps({
            "train_scenes": sorted(TRAIN_SCENES),
            "val_scenes": sorted(VAL_SCENES),
            "stats": {k: dict(v) for k, v in stats_summary.items()},
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Save visual sanity-check grid for synthetic Copy-Paste trays
    palette = np.zeros((256, 3), dtype=np.uint8)
    for c in classes_34:
        palette[c["id"]] = c["color_rgb"][::-1]
    grid_rows = []
    for stem, simg, smask in preview_cells:
        ov = cv2.addWeighted(simg, 0.55, palette[smask], 0.45, 0)
        cv2.putText(simg, stem, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        grid_rows.append(np.hstack([simg, ov]))
    if grid_rows:
        imwrite_unicode(args.output / "preview_copypaste.jpg", np.vstack(grid_rows))

    print("Enhanced datasets built at:", args.output)
    for sp in ("train", "val", "test"):
        print(f"  {sp}: {dict(stats_summary[sp])}")


if __name__ == "__main__":
    main()
