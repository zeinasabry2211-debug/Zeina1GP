#!/usr/bin/env python3
"""Copy trained checkpoints from zeina-gp zeina_results into ai-service/models/zeina/."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from config import (
    ZEINA_LINE_YOLO_DIR,
    ZEINA_MLP_DIR,
    ZEINA_RESULTS_DIR,
    ZEINA_SOURCE_LINE_YOLO,
    ZEINA_SOURCE_MLP,
    ZEINA_SOURCE_TROCR,
    ZEINA_TROCR_DIR,
)

ZEINA_SOURCE_CALIBRATOR = (
    ZEINA_RESULTS_DIR.parent / "module3_mlp_personality" / "checkpoints" / "trait_calibrator.pkl"
)
ZEINA_SOURCE_CALIBRATOR_ALT = ZEINA_RESULTS_DIR / "checkpoints" / "trait_calibrator.pkl"


def copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Missing: {src}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    print(f"  copied {src.name} -> {dst}")


def main() -> int:
    print(f"Zeina results dir: {ZEINA_RESULTS_DIR}")
    if not ZEINA_RESULTS_DIR.is_dir():
        print(f"[ERROR] Not found. Set ZEINA_RESULTS_DIR or place results at default path.")
        return 1

    ZEINA_TROCR_DIR.parent.mkdir(parents=True, exist_ok=True)

    print("Syncing Module 1 TrOCR checkpoint...")
    copy_tree(ZEINA_SOURCE_TROCR, ZEINA_TROCR_DIR)

    print("Syncing Module 3 MLP checkpoint...")
    ZEINA_MLP_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("mlp_best.pt", "scaler.pkl", "target_scaler.pkl", "split_indices.pkl"):
        src = ZEINA_SOURCE_MLP / name
        if not src.exists():
            print(f"[WARN] Missing {src}")
            continue
        shutil.copy2(src, ZEINA_MLP_DIR / name)
        print(f"  copied {name}")

    line_src = ZEINA_SOURCE_LINE_YOLO
    line_dst = ZEINA_LINE_YOLO_DIR / "weights" / "best.pt"
    if line_src.is_file():
        line_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(line_src, line_dst)
        print("  copied line_yolo/weights/best.pt")
    else:
        print("[WARN] line YOLO weights missing — run scripts/train_yolo_line_detector.py")

    cal_src = ZEINA_SOURCE_CALIBRATOR if ZEINA_SOURCE_CALIBRATOR.exists() else ZEINA_SOURCE_CALIBRATOR_ALT
    cal_dst = ZEINA_MLP_DIR.parent / "trait_calibrator.pkl"
    if cal_src.exists():
        shutil.copy2(cal_src, cal_dst)
        print(f"  copied trait_calibrator.pkl")
    else:
        print("[WARN] trait_calibrator.pkl missing — run build_iam_graphology_dataset.py on Colab")

    print("Done. Restart the AI service (or it will load models on next request).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
