#!/usr/bin/env python3
"""
Train YOLOv8n to detect handwriting text lines on synthetic IAM pages.

Each training image = several IAM line crops stacked on a white page.
Labels = one YOLO box per line (class 0: text_line).

Usage (from ai-service/):
  .venv\\Scripts\\python scripts/train_yolo_line_detector.py --samples 2000 --epochs 40

Outputs:
  models/zeina/line_yolo/weights/best.pt
  models/zeina/line_yolo/dataset/  (YOLO format)
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

AI_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI_ROOT))

from config import ZEINA_LINE_YOLO_DIR  # noqa: E402

DATASET_ROOT = ZEINA_LINE_YOLO_DIR / "dataset"
CLASS_NAME = "text_line"


def load_iam_line_images(max_samples: int, seed: int = 42) -> list[Image.Image]:
    """Load IAM-line crops from Hugging Face."""
    from datasets import load_dataset

    rng = random.Random(seed)
    print("Loading Teklia/IAM-line …")
    ds = load_dataset("Teklia/IAM-line", split="train")
    n = min(max_samples, len(ds))
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    images: list[Image.Image] = []
    for i in indices[:n]:
        row = ds[i]
        img = row.get("image") or row.get("img")
        if img is None:
            continue
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        images.append(img.convert("RGB"))
    print(f"Loaded {len(images)} IAM line images")
    return images


def synthesize_page(
    line_images: list[Image.Image],
    canvas_w: int = 800,
    gap: int = 18,
    margin: int = 24,
) -> tuple[Image.Image, list[tuple[float, float, float, float]]]:
    """
    Stack lines vertically. Return page image + YOLO labels (class, xc, yc, w, h) normalized.
    """
    resized: list[Image.Image] = []
    for img in line_images:
        lw, lh = img.size
        if lw <= 0 or lh <= 0:
            continue
        scale = min(1.0, (canvas_w - 2 * margin) / lw)
        nw, nh = max(1, int(lw * scale)), max(1, int(lh * scale))
        resized.append(img.resize((nw, nh), Image.Resampling.LANCZOS))

    if not resized:
        page = Image.new("RGB", (canvas_w, 200), (255, 255, 255))
        return page, []

    total_h = margin * 2 + sum(im.size[1] for im in resized) + gap * (len(resized) - 1)
    page = Image.new("RGB", (canvas_w, total_h), (255, 255, 255))
    labels: list[tuple[float, float, float, float]] = []
    y = margin
    for im in resized:
        nw, nh = im.size
        x0 = (canvas_w - nw) // 2
        page.paste(im, (x0, y))
        xc = (x0 + nw / 2) / canvas_w
        yc = (y + nh / 2) / total_h
        bw = nw / canvas_w
        bh = nh / total_h
        labels.append((xc, yc, bw, bh))
        y += nh + gap
    return page, labels


def build_dataset(
    line_pool: list[Image.Image],
    n_pages: int,
    lines_per_page: tuple[int, int],
    out_dir: Path,
    seed: int,
) -> None:
    rng = random.Random(seed)
    for split, count in [("train", int(n_pages * 0.85)), ("val", n_pages - int(n_pages * 0.85))]:
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            n_lines = rng.randint(lines_per_page[0], lines_per_page[1])
            picks = [rng.choice(line_pool) for _ in range(n_lines)]
            page, labels = synthesize_page(picks)
            stem = f"{split}_{idx:05d}"
            page.save(img_dir / f"{stem}.jpg", quality=92)
            with open(lbl_dir / f"{stem}.txt", "w", encoding="utf-8") as f:
                for xc, yc, bw, bh in labels:
                    f.write(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    yaml_path = out_dir / "iam_lines.yaml"
    yaml_path.write_text(
        f"path: {out_dir.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n  0: {CLASS_NAME}\n",
        encoding="utf-8",
    )
    print(f"Dataset written to {out_dir} ({n_pages} pages)")


def train_yolo(data_yaml: Path, epochs: int, imgsz: int, batch: int, device: str) -> Path:
    from ultralytics import YOLO

    base = "yolov8n.pt"
    model = YOLO(base)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(ZEINA_LINE_YOLO_DIR),
        name="train_run",
        exist_ok=True,
        patience=10,
        verbose=True,
    )
    best = ZEINA_LINE_YOLO_DIR / "train_run" / "weights" / "best.pt"
    dest_dir = ZEINA_LINE_YOLO_DIR / "weights"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "best.pt"
    if best.is_file():
        shutil.copy2(best, dest)
        print(f"Copied best weights -> {dest}")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLOv8 line detector on synthetic IAM pages")
    parser.add_argument("--samples", type=int, default=3000, help="IAM line images to load")
    parser.add_argument("--pages", type=int, default=2500, help="Synthetic pages to generate")
    parser.add_argument("--lines-min", type=int, default=3)
    parser.add_argument("--lines-max", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="", help="cuda, cpu, or empty=auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-only", action="store_true", help="Only build dataset, skip train")
    args = parser.parse_args()

    if DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT)
    line_pool = load_iam_line_images(args.samples, seed=args.seed)
    if len(line_pool) < 50:
        print("[ERROR] Need at least 50 IAM lines. Check Hugging Face access.")
        return 1

    build_dataset(
        line_pool,
        n_pages=args.pages,
        lines_per_page=(args.lines_min, args.lines_max),
        out_dir=DATASET_ROOT,
        seed=args.seed,
    )
    yaml_path = DATASET_ROOT / "iam_lines.yaml"
    if args.dataset_only:
        print("Dataset-only mode; done.")
        return 0

    device = args.device or ("0" if __import__("torch").cuda.is_available() else "cpu")
    dest = train_yolo(yaml_path, args.epochs, args.imgsz, args.batch, device)
    if not dest.is_file():
        print("[ERROR] Training finished but best.pt not found")
        return 1
    print("Done. Set LINE_DETECTOR=yolo or auto and restart the AI service.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
