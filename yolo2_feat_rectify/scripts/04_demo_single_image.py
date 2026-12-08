"""Single-image R1/R2 visual demo."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from rectify import baseline, geometry, metrics, visualize
from rectify.data import (SemanticPredictor, build_remap, imread_u, imwrite_u,
                          load_classes, pseudo_gt_quad, raw_to_sem, read_raw_mask,
                          tray_extent)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--mask", type=Path, default=None, help="optional true-course mask (.png)")
    ap.add_argument("--out", type=Path, default=C.FIGURES / "demo.jpg")
    args = ap.parse_args()

    frame = imread_u(args.image)
    if args.mask is not None:
        remap = build_remap(load_classes())
        sem = raw_to_sem(read_raw_mask(args.mask), remap)
        tag = "gt"
    else:
        sem = SemanticPredictor().predict(frame)
        tag = "pred"
    ref_quad, ref_method = pseudo_gt_quad(tray_extent(sem)) if args.mask is not None else (None, "")

    b = baseline.rectify_tray(frame, sem)
    r = geometry.rectify_tray_r2(frame, sem)
    vis = visualize.side_by_side(frame, b, r, title=f"{args.image.stem} {tag}")
    imwrite_u(args.out, vis)

    for name, res in (("baseline", b), ("r2", r)):
        ce = metrics.corner_error(res.quad_xy, ref_quad) if (res.quad_xy is not None and ref_quad is not None) else (None, None)
        print(f"{name}: method={res.method} quality_ok={res.quality_ok} AR={res.tray_aspect_ratio} "
              f"corner_px={None if ce[0] is None else round(ce[0], 2)} "
              f"score={None if not res.details else res.details.get('score', {}).get('total')}")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
