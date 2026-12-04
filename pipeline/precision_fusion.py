"""Refine disagreements between semantic and instance predictions using a trained pixel classifier."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "instance"))
from infer_seg import InstanceSegmenter

GATE_PATH = PROJECT / "runs_v2" / "fusion" / "pixel_gate.xml"


def disagreement_features(probs, baseline, instances, masks, semantic_ids):
    """Each row is one disputed pixel inside the most confident instance covering it."""
    labels = np.zeros(baseline.shape, np.uint8)
    score = np.zeros(baseline.shape, np.float32)
    inside = np.zeros_like(score)
    for inst, mask in zip(instances, masks):
        confidence = inst["confidence"]
        use = mask & (confidence > score)
        if not use.any():
            continue
        labels[use] = semantic_ids[inst["class_name"]]
        score[use] = confidence
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
        inside[use] = np.minimum(distance[use] / max(np.sqrt(mask.sum()), 1), 1)
    y, x = np.nonzero((labels != 0) & (labels != baseline))
    candidate = labels[y, x]
    current = baseline[y, x]
    features = np.column_stack(
        (
            probs[candidate, y, x],
            probs[current, y, x],
            probs[:, y, x].max(axis=0),
            score[y, x],
            inside[y, x],
            (current == 0) | (current >= 32),
        )
    ).astype(np.float32)
    return (y, x), candidate, features


class PrecisionFusion:
    def __init__(self, classes, gate_path=GATE_PATH):
        self.segmenter = InstanceSegmenter()
        self.semantic_ids = {c["name"]: c["id"] for c in classes}
        self.gate = cv2.ml.RTrees_create()
        storage = cv2.FileStorage(
            gate_path.read_text(encoding="utf8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY
        )
        self.gate.read(storage.getNode("gate"))
        storage.release()
        if not self.gate.isTrained():
            raise ValueError(f"Invalid fusion classifier: {gate_path}")

    def refine(self, probs, baseline, instances, masks):
        coords, candidate, features = disagreement_features(
            probs, baseline, instances, masks, self.semantic_ids
        )
        if candidate.size:
            _, prediction = self.gate.predict(features)
            accept = prediction.ravel() == 1
            baseline = baseline.copy()
            baseline[coords[0][accept], coords[1][accept]] = candidate[accept]
        return baseline

    def confirm_instances(self, probs, detections, instances, masks):
        """Recover an omitted instance only when its mask has independent semantic support."""
        boxes = list(detections)
        for inst, mask in zip(instances, masks):
            if inst["confidence"] < 0.55:
                continue
            cid = self.semantic_ids[inst["class_name"]]
            if probs[cid][mask].mean() < 0.20:
                continue
            left, top, right, bottom = inst["box_xyxy"]
            area = (right - left) * (bottom - top)
            duplicate = False
            for det in boxes:
                x1, y1, x2, y2 = det["box_xyxy"]
                overlap = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
                union = area + (x2 - x1) * (y2 - y1) - overlap
                if overlap > 0.35 * union:
                    duplicate = True
                    break
            if not duplicate:
                boxes.append({key: value for key, value in inst.items() if key != "mask_pixels"})
        return boxes
