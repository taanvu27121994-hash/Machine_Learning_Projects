"""Build R3 pseudo-GT corner labels for all train + test frames (no torch needed).

Writes results/r3_labels.json and prints per-scene / per-method statistics.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from rectify.r3.labels import build_label_records, label_stats

VAL_SCENES = ["8001a", "8007a"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.RESULTS / "r3_labels.json"))
    args = ap.parse_args()

    records = build_label_records(Path(args.out))
    stats = label_stats(records)

    print(f"labels -> {args.out}")
    for split, s in stats.items():
        print(f"\n[{split}] n={s['n']} trainable={s['trainable']} "
              f"({s['trainable_rate']:.1%})")
        for name, cnt in sorted(s["methods"].items(), key=lambda kv: -kv[1]):
            print(f"  {name:<28} {cnt}")
    print("\nscenes:", len(stats["train"]["scenes"]))
    for scene, cnt in sorted(stats["train"]["scenes"].items()):
        tag = " <-- val holdout" if scene in VAL_SCENES else ""
        print(f"  {scene} {cnt}{tag}")

    train_rows = [r for r in records["train"]
                  if r["trainable"] and r["scene"] not in VAL_SCENES]
    val_rows = [r for r in records["train"]
                if r["trainable"] and r["scene"] in VAL_SCENES]
    test_rows = [r for r in records["test"] if r["trainable"]]
    split = {
        "val_scenes": VAL_SCENES,
        "train": len(train_rows),
        "val": len(val_rows),
        "test_trainable": len(test_rows),
        "test_total": len(records["test"]),
    }
    print("\nsplit:", json.dumps(split, ensure_ascii=False))
    (C.RESULTS / "r3_split.json").write_text(json.dumps(split, ensure_ascii=False, indent=1),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
