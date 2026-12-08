"""Train the R3 learned four-corner model (requires CUDA torch)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from rectify.r3.train import main


def parse_args() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-scenes", default="8001a,8007a")
    ap.add_argument("--val-views", type=int, default=4)
    ap.add_argument("--out", default=str(C.PROJECT / "checkpoints" / "r3"))
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    args = ap.parse_args()
    return {
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "wd": args.wd,
        "seed": args.seed,
        "val_scenes": [s.strip() for s in args.val_scenes.split(",") if s.strip()],
        "val_views": args.val_views,
        "out": args.out,
        "pretrained": args.pretrained,
    }


if __name__ == "__main__":
    main(parse_args())
