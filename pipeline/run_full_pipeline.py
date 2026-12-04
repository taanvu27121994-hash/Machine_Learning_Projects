"""Unified end-to-end food analysis pipeline:
1) YOLO26n-sem v2 (float32 probability ONNX) + YOLO26n v2 detection fusion (with optional TTA)
2) Tray-driven Homography perspective rectification (4-edge Huber line intersection)
3) Standardized physical area (cm^2) & nutrition estimation (single tray OR before/after meal intake)
4) Synthetic progressive-eating ablation test (verifying area/kcal linearity vs detection bbox insensitivity)
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from homography_nutrition import (
    compare_before_after,
    estimate_nutrition,
    fuse_det_and_sem,
    load_nutrition_db,
    rectify_tray,
)


PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_SEM_ONNX = PROJECT / "runs_v2" / "sem_v2_512" / "food_yolo26n_sem_v2_logits.onnx"
DEFAULT_DET_ONNX = PROJECT / "runs_v2" / "det_v2_512" / "food_yolo26n_v2.onnx"
DEFAULT_SEM_CLASSES = PROJECT / "datasets_v2" / "semantic_34" / "classes.json"
DEFAULT_DET_CLASSES = PROJECT / "detection" / "model" / "classes.json"


def imread_u(path: Path) -> np.ndarray:
    arr = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img


def imwrite_u(path: Path, img: np.ndarray) -> None:
    ext = path.suffix.lower()
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in {".jpg", ".jpeg"} else [])
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())


def _find_zh_font(size: int = 16) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ):
        p = Path(candidate)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_zh_text(img_bgr: np.ndarray, lines: list[tuple[str, tuple[int, int], tuple[int, int, int]]], font_size: int = 15, outline: bool = False) -> np.ndarray:
    """Render clean Chinese/English lines onto BGR image using Pillow."""
    pil_im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_im)
    font = _find_zh_font(font_size)
    for text, (x, y), color_bgr in lines:
        draw.text((x, y), text, font=font, fill=(color_bgr[2], color_bgr[1], color_bgr[0]),
                  stroke_width=int(outline), stroke_fill=(20, 20, 20))
    return cv2.cvtColor(np.asarray(pil_im), cv2.COLOR_RGB2BGR)


class UnifiedFoodAnalyzer:
    def __init__(
        self,
        sem_onnx: Path = DEFAULT_SEM_ONNX,
        det_onnx: Path = DEFAULT_DET_ONNX,
        sem_classes_path: Path = DEFAULT_SEM_CLASSES,
        det_classes_path: Path = DEFAULT_DET_CLASSES,
        imgsz: int = 512,
        det_conf: float = 0.25,
        sem_prob_thr: float = 0.42,
        tta: bool = True,
        precision: bool = False,
        sem_size: int | None = None,
        recover_instances: bool = True,
        menu_context: bool = True,
    ):
        self.imgsz = imgsz
        self.sem_size = sem_size if sem_size is not None else (640 if precision else imgsz)
        self.det_conf = det_conf
        self.sem_prob_thr = sem_prob_thr
        self.tta = tta
        self.recover_instances = recover_instances
        self.menu_context = menu_context
        self.crop_reviewer = None
        self.sem_classes = json.loads(sem_classes_path.read_text(encoding="utf-8"))
        self.det_classes = json.loads(det_classes_path.read_text(encoding="utf-8"))
        self.precision = None
        if precision:
            from precision_fusion import PrecisionFusion
            self.precision = PrecisionFusion(self.sem_classes)
            if recover_instances:
                from crop_review import CropReviewer
                self.crop_reviewer = CropReviewer()
        self.db = load_nutrition_db()

        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = 4
        self.sem_sess = ort.InferenceSession(str(sem_onnx), sess_options=cfg, providers=["CPUExecutionProvider"])
        self.sem_in = self.sem_sess.get_inputs()[0].name
        self.det_sess = ort.InferenceSession(str(det_onnx), sess_options=cfg, providers=["CPUExecutionProvider"])
        self.det_in = self.det_sess.get_inputs()[0].name

        self.palette = np.zeros((256, 3), dtype=np.uint8)
        for c in self.sem_classes:
            self.palette[c["id"]] = c["color_rgb"][::-1]

    def _run_sem_probs(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        ratio = min(self.sem_size / h, self.sem_size / w)
        sw, sh = max(1, round(w * ratio)), max(1, round(h * ratio))
        pad_x, pad_y = (self.sem_size - sw) % 32, (self.sem_size - sh) % 32
        left, top = round(pad_x / 2 - 0.1), round(pad_y / 2 - 0.1)
        resized = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(resized, top, pad_y - top, left, pad_x - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
        logits = self.sem_sess.run(None, {self.sem_in: chw[None]})[0][0]
        logits = logits[:, top:top + sh, left:left + sw]
        logits = logits - logits.max(axis=0, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / np.maximum(exp_l.sum(axis=0, keepdims=True), 1e-8)
        return cv2.resize(probs.transpose(1, 2, 0), (w, h), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)

    def _run_det(self, frame: np.ndarray, *, review: bool = False) -> list[dict]:
        h, w = frame.shape[:2]
        scale = min(self.imgsz / w, self.imgsz / h)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        pad_w, pad_h = (self.imgsz - rw) % 32, (self.imgsz - rh) % 32
        left, top = round(pad_w / 2 - 0.1), round(pad_h / 2 - 0.1)
        resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
        raw = self.det_sess.run(None, {self.det_in: chw[None]})[0][0].T
        cats = raw[:, 4:].argmax(axis=1)
        scores = raw[np.arange(len(raw)), 4 + cats]
        threshold = min(self.det_conf, 0.04) if review else self.det_conf
        keep = (scores > threshold) & np.isfinite(raw).all(axis=1)
        if review:
            class_scores = raw[keep, 4:]
        xywh, scores, cats = raw[keep, :4], scores[keep], cats[keep]
        half = xywh[:, 2:] * 0.5
        boxes = np.concatenate((xywh[:, :2] - half, xywh[:, :2] + half), axis=1)

        order = np.argsort(-scores, kind="stable")
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        kept = []
        while len(order) and len(kept) < 50:
            best, rem = order[0], order[1:]
            kept.append(int(best))
            ul = np.maximum(boxes[best, :2], boxes[rem, :2])
            lr = np.minimum(boxes[best, 2:], boxes[rem, 2:])
            inter = np.maximum(lr - ul, 0).prod(axis=1)
            ov = inter / np.maximum(areas[best] + areas[rem] - inter, 1e-7)
            order = rem[(cats[rem] != cats[best]) | (ov <= 0.5)]

        dets = []
        for idx in kept:
            c = int(cats[idx])
            x1, y1, x2, y2 = boxes[idx]
            x1, x2 = np.clip((np.array([x1, x2]) - left) / scale, 0, w)
            y1, y2 = np.clip((np.array([y1, y2]) - top) / scale, 0, h)
            if x2 > x1 and y2 > y1:
                info = self.det_classes[c]
                dets.append({
                    "class_id": c,
                    "class_name": info["name"],
                    "label_zh": info["label_zh"],
                    "confidence": round(float(scores[idx]), 4),
                    "box_xyxy": [round(float(v), 2) for v in (x1, y1, x2, y2)],
                })
                if review:
                    dets[-1]["review_scores"] = class_scores[idx]
                    dets[-1]["review_primary"] = bool(scores[idx] > self.det_conf)
        return dets

    def detection_candidates(self, frame):
        proposals = self._run_det(frame, review=True)
        primary = [{k: v for k, v in det.items() if not k.startswith("review_")}
                   for det in proposals if det["review_primary"]]
        return primary, proposals

    def semantic_probabilities(self, frame: np.ndarray) -> np.ndarray:
        probs = self._run_sem_probs(frame)
        if self.tta:
            probs_f = self._run_sem_probs(cv2.flip(frame, 1))[:, :, ::-1]
            probs = 0.5 * (probs + probs_f)
        return probs

    def analyze_image(
        self,
        frame: np.ndarray,
        tray_width_cm: float | None = None,
        tray_height_cm: float | None = None,
    ) -> dict[str, Any]:
        probs = self.semantic_probabilities(frame)
        if self.crop_reviewer is None:
            dets = self._run_det(frame)
        else:
            dets, proposals = self.detection_candidates(frame)
        fused_mask, fused_dets = fuse_det_and_sem(probs, dets, self.sem_classes, prob_threshold=self.sem_prob_thr)
        if self.precision is not None:
            instances, masks = self.precision.segmenter.predict(frame)
            fused_mask = self.precision.refine(probs, fused_mask, instances, masks)
            if self.recover_instances:
                confirmed = self.precision.confirm_instances(probs, fused_dets, instances, masks)
                fused_dets = self.crop_reviewer.review(
                    self, frame, fused_dets, confirmed, proposals, instances, masks,
                    menu_context=self.menu_context,
                )
        rect = rectify_tray(frame, fused_mask, tray_class_id=32, out_w=480, out_h=300)
        nutrition = estimate_nutrition(rect.warped_mask, self.sem_classes, self.db, tray_width_cm, tray_height_cm)
        return {
            "raw_dets": dets,
            "fused_mask": fused_mask,
            "fused_dets": fused_dets,
            "rect": rect,
            "nutrition": nutrition,
        }

    def render_report_panel(self, frame: np.ndarray, res: dict[str, Any], title: str = "") -> np.ndarray:
        """Render clean side-by-side visualization:
        Left: Original + tray quad + food semantic overlay
        Middle: Homography-rectified standard view + semantic overlay
        Right: Chinese nutrition breakdown panel
        """
        mask = res["fused_mask"]
        rect = res["rect"]
        nut = res["nutrition"]

        h, w = frame.shape[:2]
        # Left pane: highlight foods (1..31) strongly and tray outline with quad
        left = frame.copy()
        food_fg = (mask >= 1) & (mask <= 31)
        ov_left = cv2.addWeighted(frame, 0.48, self.palette[mask], 0.52, 0)
        left[food_fg] = ov_left[food_fg]
        if rect.quad_xy is not None:
            cv2.polylines(left, [rect.quad_xy.astype(np.int32)], True, (0, 255, 180), 2, cv2.LINE_AA)
            for pt in rect.quad_xy:
                cv2.circle(left, (int(round(pt[0])), int(round(pt[1]))), 4, (0, 90, 255), -1)
        reviewed_labels = []
        for det in res.get("fused_dets", []):
            if det.get("review_method"):
                x1, y1, x2, y2 = (round(v) for v in det["box_xyxy"])
                color = (30, 220, 255)
                cv2.rectangle(left, (x1, y1), (x2, y2), color, 2)
                reviewed_labels.append((f"复核 {det['label_zh']}", (x1, max(0, y1 - 17)), color))
        if reviewed_labels:
            left = draw_zh_text(left, reviewed_labels, font_size=14, outline=True)

        # Resize left to match rectified height (300)
        target_h = rect.warped_img.shape[0]
        left_w = round(w * (target_h / h))
        left_resized = cv2.resize(left, (left_w, target_h), interpolation=cv2.INTER_LINEAR)

        # Middle pane: rectified canonical tray + food overlay
        mid = rect.warped_img.copy()
        mid_fg = (rect.warped_mask >= 1) & (rect.warped_mask <= 31)
        ov_mid = cv2.addWeighted(mid, 0.50, self.palette[rect.warped_mask], 0.50, 0)
        mid[mid_fg] = ov_mid[mid_fg]

        left_resized = draw_zh_text(
            left_resized,
            [(f"原图 + 分割 + 餐盘四角 {title}".strip(), (10, 8), (255, 255, 255))],
            font_size=14,
        )
        mid = draw_zh_text(
            mid,
            [(f"Homography 拉正俯视图 (AR={rect.tray_aspect_ratio:.2f})", (10, 8), (180, 255, 220))],
            font_size=14,
        )

        # Right pane: nutrition table
        panel_w = 340
        panel = np.full((target_h, panel_w, 3), (24, 28, 34), dtype=np.uint8)
        t = nut["totals"]
        lines = [
            ("标准化面积与营养估算", (14, 10), (110, 225, 255)),
            (f"总热量: {t['kcal']:.0f} kcal | 总重: {t['weight_g']:.0f} g", (14, 34), (245, 248, 250)),
            (f"蛋白 {t['protein_g']:.1f}g  脂肪 {t['fat_g']:.1f}g  碳水 {t['carbs_g']:.1f}g", (14, 56), (190, 215, 235)),
            ("--------------------------------------", (14, 74), (90, 105, 120)),
        ]
        y = 92
        for item in nut["items"][:9]:
            cid = item["class_id"]
            c_bgr = tuple(int(v) for v in self.palette[cid])
            cv2.rectangle(panel, (14, y + 4), (25, y + 15), c_bgr, -1)
            txt = f"{item['label_zh']}  {item['area_cm2']:.1f}cm²  ~{item['estimated_weight_g']:.0f}g  {item['kcal']:.0f}kcal"
            lines.append((txt, (32, y), (230, 238, 245)))
            y += 22
        panel = draw_zh_text(panel, lines, font_size=13)
        return np.hstack([left_resized, mid, panel])


def run_progressive_eating_ablation(analyzer: UnifiedFoodAnalyzer, test_img_dir: Path, test_mask_dir: Path, out_dir: Path) -> dict:
    """Simulate progressive eating (0%, 25%, 50%, 75% food removal with plate-color inpainting)
    to quantitatively verify that sem + Homography tracks remaining portion & kcal linearly,
    whereas bounding-box detection remains insensitive to interior erosion.
    """
    sample_stems = ["1005a", "2002a", "4003a", "8006a"]
    removal_fracs = [0.0, 0.25, 0.50, 0.75]
    records = []
    vis_rows = []

    for stem in sample_stems:
        img = imread_u(test_img_dir / f"{stem}.jpg")
        gt_mask = cv2.imdecode(np.frombuffer((test_mask_dir / f"{stem}.png").read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        # Harmonic diffusion seeded solely from tray/plate (gt_mask==32) so erased bites
        # reveal clean ceramic plate / cardboard tray with zero neighbor-food color bleeding.
        known = (gt_mask == 32)
        if np.any(known):
            clean_surface = np.zeros_like(img, dtype=np.float32)
            clean_surface[known] = img[known].astype(np.float32)
            w_map = known.astype(np.float32)
            k = np.ones((7, 7), np.float32)
            for _ in range(22):
                num = cv2.filter2D(clean_surface, -1, k, borderType=cv2.BORDER_REPLICATE)
                den = cv2.filter2D(w_map, -1, k, borderType=cv2.BORDER_REPLICATE)
                fill_here = (~known) & (den > 1e-3)
                for c in range(3):
                    clean_surface[:, :, c] = np.where(fill_here, num[:, :, c] / np.maximum(den, 1e-3), clean_surface[:, :, c])
                known = known | fill_here
                w_map = known.astype(np.float32)
                if np.all(known):
                    break
            clean_surface = np.clip(cv2.GaussianBlur(clean_surface, (9, 9), 0), 0, 255).astype(np.uint8)
        else:
            clean_surface = np.full_like(img, 200)

        # Base full-tray prediction (solid/caloric foods; exclude 0-kcal plastic water bottle from solid eating simulation)
        def _solid_area(res_dict: dict) -> float:
            return sum(x["area_cm2"] for x in res_dict["nutrition"]["items"] if x["class_id"] != 31)

        def _solid_det_area(res_dict: dict) -> float:
            return sum(
                (d["box_xyxy"][2] - d["box_xyxy"][0]) * (d["box_xyxy"][3] - d["box_xyxy"][1])
                for d in res_dict["raw_dets"]
                if d["class_name"] != "water"
            )

        full_res = analyzer.analyze_image(img)
        full_kcal = max(full_res["nutrition"]["totals"]["kcal"], 1.0)
        full_area = max(_solid_area(full_res), 1.0)
        full_det_area = max(_solid_det_area(full_res), 1.0)

        h, w = img.shape[:2]
        food_ys, food_xs = np.where((gt_mask >= 1) & (gt_mask <= 30))
        if len(food_xs) == 0:
            continue

        row_cells = []
        for frac in removal_fracs:
            if frac == 0.0:
                sim_img = img.copy()
            else:
                # Realistic interior + side spoon scooping: keeps a coherent remaining crescent/portion
                # rather than an atomized 2px ring, while maintaining wider outer bounding box extent.
                sim_img = img.copy()
                erase_mask = np.zeros((h, w), dtype=np.uint8)
                for cid in range(1, 31):  # solid/caloric items (skip transparent water bottle cid=31)
                    dish = (gt_mask == cid).astype(np.uint8)
                    area_px = int(dish.sum())
                    if area_px < 20:
                        continue
                    dist = cv2.distanceTransform(dish, cv2.DIST_L2, 5)
                    ys, xs = np.where(dish > 0)
                    d_norm = dist[ys, xs] / max(float(dist.max()), 1.0)
                    x_norm = (xs - xs.min()) / max(float(xs.max() - xs.min()), 1.0)
                    y_norm = (ys - ys.min()) / max(float(ys.max() - ys.min()), 1.0)
                    eat_score = 0.75 * d_norm + 1.15 * (1.0 - x_norm) + 0.35 * (1.0 - y_norm)
                    cutoff = np.percentile(eat_score, (1.0 - frac) * 100.0)
                    sel = eat_score >= cutoff
                    erase_mask[ys[sel], xs[sel]] = 255
                alpha = cv2.GaussianBlur((erase_mask > 0).astype(np.float32), (3, 3), 0)[..., None]
                sim_img = np.clip(alpha * clean_surface.astype(np.float32) + (1.0 - alpha) * img.astype(np.float32), 0, 255).astype(np.uint8)

            r = analyzer.analyze_image(sim_img)
            rem_kcal_ratio = r["nutrition"]["totals"]["kcal"] / full_kcal
            rem_area_ratio = _solid_area(r) / full_area
            det_box_area = _solid_det_area(r)
            det_ratio = det_box_area / full_det_area
            records.append({
                "stem": stem,
                "eaten_frac_gt": frac,
                "expected_remaining_ratio": round(1.0 - frac, 2),
                "sem_homography_area_ratio": round(rem_area_ratio, 3),
                "sem_homography_kcal_ratio": round(rem_kcal_ratio, 3),
                "det_bbox_area_ratio": round(det_ratio, 3),
            })
            if stem == "4003a":
                cell = r["rect"].warped_img.copy()
                fg = (r["rect"].warped_mask >= 1) & (r["rect"].warped_mask <= 31)
                ov = cv2.addWeighted(cell, 0.5, analyzer.palette[r["rect"].warped_mask], 0.5, 0)
                cell[fg] = ov[fg]
                cell = draw_zh_text(
                    cell,
                    [(f"吃掉 {int(frac*100)}% | 面积 {rem_area_ratio*100:.0f}% | 热量 {r['nutrition']['totals']['kcal']:.0f}kcal", (8, 8), (255, 255, 200))],
                    font_size=13,
                )
                row_cells.append(cv2.resize(cell, (320, 200)))

        if row_cells:
            vis_rows.append(np.hstack(row_cells))

    if vis_rows:
        imwrite_u(out_dir / "progressive_eating_ablation.jpg", np.vstack(vis_rows))

    # Aggregate mean errors across samples
    summary_by_frac = {}
    for frac in removal_fracs:
        sub = [x for x in records if x["eaten_frac_gt"] == frac]
        exp_r = 1.0 - frac
        sem_err = float(np.mean([abs(x["sem_homography_area_ratio"] - exp_r) for x in sub]))
        det_err = float(np.mean([abs(x["det_bbox_area_ratio"] - exp_r) for x in sub]))
        summary_by_frac[f"eaten_{int(frac*100)}pct"] = {
            "expected_remaining": exp_r,
            "mean_sem_homography_area_ratio": round(float(np.mean([x["sem_homography_area_ratio"] for x in sub])), 3),
            "mean_sem_homography_kcal_ratio": round(float(np.mean([x["sem_homography_kcal_ratio"] for x in sub])), 3),
            "mean_det_bbox_area_ratio": round(float(np.mean([x["det_bbox_area_ratio"] for x in sub])), 3),
            "sem_homography_mae": round(sem_err, 3),
            "det_bbox_mae": round(det_err, 3),
        }

    out = {"summary": summary_by_frac, "records": records}
    (out_dir / "progressive_eating_ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _pick_image(title: str = "选择要分析的餐盘图片") -> Path | None:
    import tkinter as tk
    from tkinter import filedialog

    runtime_tcl = PROJECT / "runtime" / "tcl"
    if runtime_tcl.is_dir():
        os.environ.setdefault("TCL_LIBRARY", str(runtime_tcl / "tcl8.6"))
        os.environ.setdefault("TK_LIBRARY", str(runtime_tcl / "tk8.6"))
    root = tk.Tk()
    root.withdraw()
    try:
        sel = filedialog.askopenfilename(
            parent=root,
            title=title,
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp"), ("所有文件", "*.*")],
        )
    finally:
        root.destroy()
    return Path(sel) if sel else None


def _show_preview(vis: np.ndarray, title: str = "Food AI Pipeline  |  Press Q or Esc to exit") -> None:
    cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    h, w = vis.shape[:2]
    scale = min(1240 / max(w, 1), 780 / max(h, 1), 1.6)
    cv2.resizeWindow(title, max(1, round(w * scale)), max(1, round(h * scale)))
    cv2.imshow(title, vis)
    try:
        while True:
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            time.sleep(0.01)
    finally:
        cv2.destroyAllWindows()


def _find_demo_image() -> Path:
    for cand in (
        PROJECT / "示例测试图" / "4003a.jpg",
        PROJECT / "datasets_v2" / "semantic_34" / "images" / "test" / "4003a.jpg",
        PROJECT / "semantic" / "示例" / "餐盘.jpg",
        PROJECT / "detection" / "示例" / "餐盘.jpg",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("未找到示例餐盘图片，请使用 --image 指定图片路径。")


def _print_nutrition_summary(title: str, res: dict[str, Any]) -> None:
    rect = res["rect"]
    nut = res["nutrition"]
    tot = nut["totals"]
    print(f"\n=== {title} | Homography={rect.method} AR={rect.tray_aspect_ratio:.3f} ok={rect.quality_ok} ===", flush=True)
    if rect.warning:
        print(f"[注意] {rect.warning}", flush=True)
    portions = Counter(det["label_zh"] for det in res["fused_dets"])
    print("检测份数：" + ("、".join(f"{name} × {n}" for name, n in portions.items()) or "0"), flush=True)
    print(
        f"总计: 热量 {tot['kcal']:.1f} kcal | 估算重量 {tot['weight_g']:.1f} g | "
        f"蛋白 {tot['protein_g']:.1f}g  脂肪 {tot['fat_g']:.1f}g  碳水 {tot['carbs_g']:.1f}g",
        flush=True,
    )
    for item in nut["items"]:
        print(
            f"  - {item['label_zh']:<8} {item['area_cm2']:>5.1f}cm²  "
            f"~{item['estimated_weight_g']:>5.1f}g  {item['kcal']:>5.1f}kcal  ({item['method']})",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="餐盘图片路径")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--demo", action="store_true", help="运行内置示例餐盘图片")
    parser.add_argument("--pick", action="store_true", help="弹窗选择单张餐盘图片")
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--pick-before-after", action="store_true", help="弹窗分别选择餐前与餐后图片对比净摄入")
    parser.add_argument("--progressive-ablation", action="store_true")
    parser.add_argument("--preview", action="store_true", help="弹窗可视化预览分析结果")
    parser.add_argument("--sem-onnx", type=Path, default=DEFAULT_SEM_ONNX)
    parser.add_argument("--det-onnx", type=Path, default=DEFAULT_DET_ONNX)
    parser.add_argument("--mode", choices=("precision", "original"),
                        help="precision 使用训练后的融合模型；original 使用原 512 双模型配置")
    parser.add_argument("--conservative-count", action="store_true", help="保留优化分割，计数时关闭实例补框")
    parser.add_argument("--no-menu-context", action="store_true", help="新菜单仅用图像复核，关闭训练菜单搭配辅助")
    parser.add_argument("--output", type=Path, default=PROJECT / "pipeline_results")
    parser.add_argument("--tray-width-cm", type=float, default=None)
    parser.add_argument("--tray-height-cm", type=float, default=None)
    args = parser.parse_args()

    precision = args.mode == "precision" if args.mode else (
        args.sem_onnx == DEFAULT_SEM_ONNX and args.det_onnx == DEFAULT_DET_ONNX
    )
    analyzer = UnifiedFoodAnalyzer(sem_onnx=args.sem_onnx, det_onnx=args.det_onnx, precision=precision,
                                   recover_instances=not args.conservative_count, menu_context=not args.no_menu_context)
    args.output.mkdir(parents=True, exist_ok=True)

    if args.progressive_ablation:
        test_imgs = PROJECT / "datasets_v2" / "semantic_34" / "images" / "test"
        test_masks = PROJECT / "datasets_v2" / "semantic_34" / "masks" / "test"
        res = run_progressive_eating_ablation(analyzer, test_imgs, test_masks, args.output)
        print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
        return

    before_path, after_path = args.before, args.after
    if args.pick_before_after:
        before_path = _pick_image("第 1 步：选择【餐前】餐盘图片")
        if before_path is None:
            return
        after_path = _pick_image("第 2 步：选择【餐后】餐盘图片")
        if after_path is None:
            return

    if before_path and after_path:
        b_img, a_img = imread_u(before_path), imread_u(after_path)
        b_res = analyzer.analyze_image(b_img, args.tray_width_cm, args.tray_height_cm)
        a_res = analyzer.analyze_image(a_img, args.tray_width_cm, args.tray_height_cm)
        diff = compare_before_after(
            b_res["rect"].warped_mask,
            a_res["rect"].warped_mask,
            analyzer.sem_classes,
            analyzer.db,
            args.tray_width_cm,
            args.tray_height_cm,
        )
        p1 = analyzer.render_report_panel(b_img, b_res, title=f"餐前 {before_path.name}")
        p2 = analyzer.render_report_panel(a_img, a_res, title=f"餐后 {after_path.name}")
        vis = np.vstack([p1, p2])
        out_img = args.output / "before_after_comparison.jpg"
        out_json = args.output / "before_after_nutrition.json"
        imwrite_u(out_img, vis)
        out_json.write_text(json.dumps(diff, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(diff, ensure_ascii=False, indent=2))
        print(f"\n对比图与营养摄入 JSON 已保存至: {args.output}", flush=True)
        if args.preview:
            _show_preview(vis, "Before / After Meal Intake Analysis  |  Q / Esc")
        return

    img_path = args.image or args.source
    if args.demo:
        img_path = _find_demo_image()
    elif img_path is None:
        img_path = _pick_image("选择要分析的餐盘图片")
    if img_path is None:
        return

    img_path = img_path.expanduser().resolve(strict=True)
    img = imread_u(img_path)
    res = analyzer.analyze_image(img, args.tray_width_cm, args.tray_height_cm)
    panel = analyzer.render_report_panel(img, res, title=img_path.name)
    out_img = args.output / f"{img_path.stem}_report.jpg"
    out_json = args.output / f"{img_path.stem}_nutrition.json"
    imwrite_u(out_img, panel)
    out_json.write_text(
        json.dumps({
            "homography": {
                "method": res["rect"].method,
                "tray_aspect_ratio": res["rect"].tray_aspect_ratio,
                "quality_ok": res["rect"].quality_ok,
                "warning": res["rect"].warning,
            },
            "detections": res["fused_dets"],
            "nutrition": res["nutrition"],
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _print_nutrition_summary(img_path.name, res)
    print(f"\n报告已保存至: {out_img}", flush=True)
    if args.preview:
        _show_preview(panel)
    return


if __name__ == "__main__":
    main()
