"""Compatibility entry point for training/train_pixel_fusion.py."""
from pathlib import Path
import runpy


def main():
    script = Path(__file__).resolve().parents[1] / "training" / "train_pixel_fusion.py"
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
