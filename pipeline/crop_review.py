"""Second opinion on low-confidence food detections using appearance inside each box."""

from pathlib import Path

import cv2
import numpy as np
from homography_nutrition import CONFUSION_GROUPS

MODEL_PATH = Path(__file__).resolve().parents[1] / "runs_v2/fusion/crop_classifier.xml"


def crop_features(frame, box):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    left, top = np.clip(np.floor([x1, y1]).astype(int), 0, [width, height])
    right, bottom = np.clip(np.ceil([x2, y2]).astype(int), 0, [width, height])
    crop = frame[top:bottom, left:right]
    if not crop.size:
        return None
    crop = cv2.resize(crop, (48, 48))
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gradient = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    features = [min(x2 - x1, y2 - y1) / max(x2 - x1, y2 - y1, 1)]
    # Centre and border describe the food and its container. Pooling avoids learning tray orientation.
    for a, b in ((0, 48), (8, 40), (16, 32)):
        for channel in cv2.split(lab[a:b, a:b]):
            features.extend(np.percentile(channel, (10, 25, 50, 75, 90)))
        hist = cv2.calcHist([hsv[a:b, a:b]], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
        features.extend(hist / hist.sum())
        features.extend(np.percentile(gradient[a:b, a:b], (25, 50, 75, 90)))
    return np.asarray(features, dtype=np.float32)


def overlap(a, b):
    l, t, r, d = a
    x, y, u, v = b
    intersection = max(0, min(r, u) - max(l, x)) * max(0, min(d, v) - max(t, y))
    return intersection / max((r - l) * (d - t) + (u - x) * (v - y) - intersection, 1e-8)


class CropReviewer:
    def review(self, model, frame, counted, confirmed, proposals, instances, masks, *, menu_context):
        filtered = remove_contained_additions(counted, confirmed[len(counted) :], instances, masks)
        votes = self.votes(frame, proposals)
        reviewed = review_candidates(
            filtered, proposals, votes, model.det_classes, 0.60, allow_recovery=False
        )
        if not menu_context:
            return reviewed
        mirror = mirrored_proposals(model, frame)
        return contextual_review(
            reviewed, proposals, votes, mirror, instances, model.det_classes, self.profiles, 0.75
        )

    def __init__(self, path=MODEL_PATH):
        storage = cv2.FileStorage(
            path.read_text(encoding="utf8"), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY
        )
        self.model = cv2.ml.RTrees_create()
        self.model.read(storage.getNode("crop_forest"))
        self.profiles = storage.getNode("menu_profiles").mat()
        storage.release()

    def votes(self, frame, boxes):
        if not boxes:
            return []
        features = [crop_features(frame, d["box_xyxy"]) for d in boxes]
        valid = [i for i, row in enumerate(features) if row is not None]
        scores = np.zeros((len(boxes), 32), dtype=np.float32)
        if valid:
            votes = self.model.getVotes(np.stack([features[i] for i in valid]), 0)
            scores[np.ix_(valid, votes[0].astype(int))] = votes[1:] / votes[1:].sum(axis=1, keepdims=True)
        return scores


def remove_contained_additions(counted, extras, instances, masks):
    result = list(counted)
    for extra in extras:
        source = next(
            i
            for i, inst in enumerate(instances)
            if inst["box_xyxy"] == extra["box_xyxy"] and inst["class_id"] == extra["class_id"]
        )
        mask = masks[source]
        total = int(mask.sum())
        duplicate = False
        for det in result:
            if det["class_id"] != extra["class_id"]:
                continue
            x, y, r, b = det["box_xyxy"]
            covered = mask[int(np.floor(y)) : int(np.ceil(b)), int(np.floor(x)) : int(np.ceil(r))].sum()
            if covered >= 0.70 * total:
                duplicate = True
                break
        if not duplicate:
            result.append(extra)
    return result


def review_candidates(counted, proposals, votes, classes, min_vote, allow_recovery=True):
    """Require agreement between local appearance and detector alternatives before adding or relabeling."""
    result = list(counted)
    for proposal, local in zip(proposals, votes):
        label = int(np.argmax(local))
        vote = float(local[label])
        if label == 31 or vote < min_vote or vote - np.partition(local, -2)[-2] < 0.20:
            continue
        box = proposal["box_xyxy"]
        existing = next(
            (
                i
                for i, d in enumerate(result)
                if d["class_id"] == proposal["class_id"] and d["box_xyxy"] == box
            ),
            None,
        )
        if existing is not None and (label == proposal["class_id"] or proposal["confidence"] >= 0.70):
            continue
        if existing is None and not allow_recovery:
            continue
        # Anchor-level class scores are independent sigmoid outputs. A neighbouring
        # anchor can carry the alternative label for the same object.
        support = max(
            float(other["review_scores"][label])
            for other in proposals
            if other is proposal or overlap(box, other["box_xyxy"]) >= 0.60
        )
        if support < (0.01 if existing is not None else 0.025):
            continue
        if existing is None and any(overlap(box, d["box_xyxy"]) > 0.40 for d in result):
            continue
        info = classes[label]
        updated = dict(
            class_id=label,
            class_name=info["name"],
            label_zh=info["label_zh"],
            confidence=round((support * vote) ** 0.5, 4),
            box_xyxy=box,
            review_method="crop",
            crop_vote=round(vote, 4),
        )
        if existing is None:
            result.append(updated)
        else:
            result[existing] = updated
    return result


def mirrored_proposals(model, frame):
    proposals = model._run_det(cv2.flip(frame, 1), review=True)
    width = frame.shape[1]
    for det in proposals:
        left, top, right, bottom = det["box_xyxy"]
        det["box_xyxy"] = [width - right, top, width - left, bottom]
    return proposals


def contained_fraction(box, container):
    l, t, r, b = box
    x, y, u, v = container
    inter = max(0, min(r, u) - max(l, x)) * max(0, min(b, v) - max(t, y))
    return inter / max((r - l) * (b - t), 1e-8)


def contextual_review(counted, proposals, votes, mirror, instances, classes, profiles, min_match):
    """Resolve a visually plausible package confusion only when other detected dishes support one label."""
    result = list(counted)
    reliable = {d["class_id"] for d in counted if d["confidence"] >= 0.55}
    id_by_name = {c["name"]: c["id"] for c in classes}
    menus = [set(np.flatnonzero(row)) for row in profiles]
    for group in CONFUSION_GROUPS:
        ids = {id_by_name[n] for n in group}
        observed = reliable - ids
        if len(observed) < 3:
            continue
        # Score using only OTHER dishes, so the uncertain label cannot confirm itself.
        scores = [len(observed & (menu - ids)) / len(observed | (menu - ids)) for menu in menus]
        best = max(scores)
        if best < min_match:
            continue
        close = [menu & ids for menu, score in zip(menus, scores) if score >= best - 0.15]
        if len(close[0]) != 1 or any(c != close[0] for c in close):
            continue
        label = next(iter(close[0]))
        for p, local in zip(proposals, votes):
            if p["class_id"] not in ids or not 0.06 <= p["confidence"] < 0.75:
                continue
            if local[p["class_id"]] >= 0.80 and label != p["class_id"]:
                continue
            box = p["box_xyxy"]
            ov, index = max(
                ((overlap(box, d["box_xyxy"]), i) for i, d in enumerate(result)), default=(0, -1)
            )
            if ov >= 0.35:
                old = result[index]
                if (
                    ov < 0.60
                    or old["class_id"] not in ids
                    or old["class_id"] == label
                    or old["confidence"] >= 0.75
                ):
                    continue
            else:
                index = None
                if not any(
                    d["class_id"] in ids
                    and d["confidence"] >= 0.15
                    and overlap(box, d["box_xyxy"]) >= 0.55
                    for d in (*mirror, *instances)
                ):
                    continue
            if any(
                i != index and d["class_id"] == label and contained_fraction(box, d["box_xyxy"]) >= 0.70
                for i, d in enumerate(result)
            ):
                continue
            info = classes[label]
            updated = dict(
                class_id=label,
                class_name=info["name"],
                label_zh=info["label_zh"],
                confidence=round(float(p["confidence"] * best) ** 0.5, 4),
                box_xyxy=box,
                context_match=round(best, 4),
                review_method="menu_context",
            )
            if index is None:
                result.append(updated)
            else:
                result[index] = updated
    return result
