"""Shared audit routines for real frames (GT masks and predicted masks)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

import config as C
from . import baseline, geometry, metrics
from .data import (imread_u, pseudo_gt_quad, raw_to_sem, read_raw_mask,
                   scene_of, tray_extent)


def _method_is_fallback(method: str) -> bool:
    m = method.lower()
    return ("fallback" in m) or ("minarearect" in m) or ("resize" in m) or ("no_candidate" in m)


def _evaluate_quad(quad: np.ndarray | None, method: str, quality_ok: bool,
                   sem_mask: np.ndarray, gt_quad: np.ndarray | None,
                   gt_method: str, score: float | None = None) -> dict:
    rec = {
        "method": method,
        "quality_ok": bool(quality_ok),
        "fallback": _method_is_fallback(method),
        "gt_method": gt_method,
        "score": None if score is None else round(float(score), 4),
    }
    if quad is None:
        rec.update({"projected_ar": None, "corner_px": None, "corner_norm": None,
                    "extent_iou": None, "fg_coverage": None, "fg_border": None})
        return rec

    extent = tray_extent(sem_mask)
    rec["projected_ar"] = round(metrics.projected_ar(quad), 4)
    rec["extent_iou"] = round(metrics.quad_iou_with_mask(quad, extent), 4)
    warped = metrics.warp_tray(extent, quad)
    rec["fg_coverage"] = round(float((warped > 0).mean()), 4)
    rec["fg_border"] = round(metrics.border_score(warped), 4)
    if gt_quad is not None:
        px, norm = metrics.corner_error(quad, gt_quad)
        rec["corner_px"] = round(px, 3)
        rec["corner_norm"] = round(norm, 5)
    else:
        rec["corner_px"] = None
        rec["corner_norm"] = None
    return rec


def audit_one(frame: np.ndarray, sem_mask: np.ndarray, method_name: str,
              gt_quad: np.ndarray | None = None, gt_method: str = "") -> dict:
    if gt_quad is None:
        extent = tray_extent(sem_mask)
        gt_quad, gt_method = pseudo_gt_quad(extent)

    if method_name == "baseline":
        tray = (sem_mask == C.TRAY_ID).astype(np.uint8)
        quad, method = baseline.fit_quad_from_edges(tray)
        if quad is not None:
            ok, ar, _, _ = baseline.quad_metrics(quad, sem_mask.shape[1], sem_mask.shape[0])
        else:
            ok = False
        return _evaluate_quad(quad, method, ok, sem_mask, gt_quad, gt_method)

    if method_name == "r2":
        quad, method, det, _ = geometry.fit_quad_r2(frame, sem_mask)
        if quad is not None:
            ok, _, _, _ = baseline.quad_metrics(quad, sem_mask.shape[1], sem_mask.shape[0])
            ok = geometry.r2_quality_ok(det, ok)
        else:
            ok = False
        return _evaluate_quad(quad, method, ok, sem_mask, gt_quad, gt_method,
                              score=None if not det else det.get("total"))

    raise ValueError(method_name)


def audit_real(images: list[Path], mask_dir: Path, remap: np.ndarray,
               predictor=None, method_name: str = "baseline",
               limit: int | None = None, step: int = 1) -> list[dict]:
    records: list[dict] = []
    files = images[::step]
    if limit is not None:
        files = files[:limit]
    for i, img_path in enumerate(files, 1):
        stem = img_path.stem
        frame = imread_u(img_path)
        raw_path = mask_dir / f"{stem}.png"
        sem_gt = raw_to_sem(read_raw_mask(raw_path), remap)
        ref_quad, ref_method = pseudo_gt_quad(tray_extent(sem_gt))

        rec = audit_one(frame, sem_gt, method_name, gt_quad=ref_quad, gt_method=ref_method)
        rec.update({"stem": stem, "scene": scene_of(stem), "source": "gt", "method_name": method_name})
        records.append(rec)

        if predictor is not None:
            sem_pred = predictor.predict(frame)
            rec_p = audit_one(frame, sem_pred, method_name, gt_quad=ref_quad, gt_method=ref_method)
            rec_p.update({"stem": stem, "scene": scene_of(stem), "source": "pred", "method_name": method_name})
            records.append(rec_p)

        if i % 100 == 0:
            print(f"  {method_name}: {i}/{len(files)}", flush=True)
    return records


def _summary(records: list[dict]) -> dict:
    def vals(key):
        return [r[key] for r in records if r.get(key) is not None]

    return {
        "n": len(records),
        "quality_ok_rate": round(float(np.mean([r["quality_ok"] for r in records])), 4) if records else None,
        "fallback_rate": round(float(np.mean([r["fallback"] for r in records])), 4) if records else None,
        "corner_px": metrics.summarize(vals("corner_px")),
        "corner_norm": metrics.summarize(vals("corner_norm")),
        "projected_ar": metrics.summarize(vals("projected_ar")),
        "extent_iou": metrics.summarize(vals("extent_iou")),
        "fg_coverage": metrics.summarize(vals("fg_coverage")),
        "fg_border": metrics.summarize(vals("fg_border")),
        "score": metrics.summarize(vals("score")),
        "methods": {m: sum(1 for r in records if r["method"] == m) for m in sorted({r["method"] for r in records})},
    }


def summarize_records(records: list[dict]) -> dict:
    out: dict = {}
    for source in ("gt", "pred"):
        sub = [r for r in records if r["source"] == source]
        if not sub:
            continue
        out[source] = {
            "all": _summary(sub),
            # exclude pseudo-GT fallbacks where the reference itself is minAreaRect
            "approx_gt_only": _summary([r for r in sub if "minAreaRect" not in r["gt_method"]]),
            "by_scene": {},
        }
        scenes = defaultdict(list)
        for r in sub:
            scenes[r["scene"]].append(r)
        for scene, rows in sorted(scenes.items()):
            out[source]["by_scene"][scene] = _summary(rows)
    return out


def save_records(records: list[dict], path: Path) -> None:
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
