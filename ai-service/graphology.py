"""
Extract 16 handwriting graphology features + writing speed proxy from an image.
Used for Module 3 personality inference (aligned train/inference distribution).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

FEATURE_NAMES = ["Writing_Speed_wpm"] + [f"Feature_{i}" for i in range(1, 16)]


def extract_features_from_pil(img: Image.Image) -> np.ndarray:
    """Extract 16 features from a PIL image (L or RGB)."""
    arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    return _features_from_array(arr)


def extract_features(image_path: str | Path) -> np.ndarray:
    """Return feature vector of shape (16,) matching zeina-gp CSV columns."""
    return extract_features_from_pil(Image.open(image_path))


def _features_from_array(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape
    ink = 1.0 - arr
    mask = ink > 0.35
    ink_ratio = float(mask.mean()) if mask.size else 0.0

    if not mask.any():
        return np.zeros(16, dtype=np.float32)

    ys, xs = np.where(mask)
    height_span = float(ys.max() - ys.min() + 1)
    width_span = float(xs.max() - xs.min() + 1)
    centroid_y = float(ys.mean())
    centroid_x = float(xs.mean())

    # Slant via horizontal center of mass per row
    row_centers = []
    step_y = max(1, int(height_span // 20) or 1)
    for y in range(int(ys.min()), int(ys.max()) + 1, step_y):
        row_mask = mask[y, :]
        if row_mask.any():
            row_centers.append(float(np.where(row_mask)[0].mean()))
    slant = float(np.std(row_centers)) if len(row_centers) > 2 else 0.0

    # Pressure proxy: mean ink intensity on strokes
    pressure = float(ink[mask].mean())

    # Spacing: horizontal gaps between ink runs
    col_ink = mask.mean(axis=0)
    gaps = []
    in_gap = False
    gap_len = 0
    for v in col_ink:
        if v < 0.05:
            gap_len += 1
            in_gap = True
        elif in_gap:
            gaps.append(gap_len)
            gap_len = 0
            in_gap = False
    spacing = float(np.mean(gaps)) if gaps else 0.0

    # Baseline waviness
    row_means = []
    step = max(1, h // 40)
    for y in range(0, h, step):
        if mask[y, :].any():
            row_means.append(float(np.where(mask[y, :])[0].mean()))
    baseline_var = float(np.std(row_means)) if len(row_means) > 2 else 0.0

    # Stroke density
    edges = np.abs(np.diff(arr, axis=1)).sum() + np.abs(np.diff(arr, axis=0)).sum()
    stroke_density = float(edges / (h * w + 1e-6))

    # Letter size variability (row ink run lengths)
    run_lengths = []
    for y in range(h):
        row = mask[y, :]
        if not row.any():
            continue
        in_run = False
        run = 0
        for v in row:
            if v:
                run += 1
                in_run = True
            elif in_run:
                run_lengths.append(run)
                run = 0
                in_run = False
        if in_run:
            run_lengths.append(run)
    size_var = float(np.std(run_lengths) / (np.mean(run_lengths) + 1e-6)) if len(run_lengths) > 1 else 0.0

    # Writing speed proxy (wpm-like scale 20–80)
    speed = 20.0 + min(60.0, stroke_density * 400.0 + ink_ratio * 30.0)

    feats = np.array(
        [
            speed,
            ink_ratio * 10.0,
            slant,
            pressure * 5.0,
            spacing / max(w, 1) * 100.0,
            baseline_var / max(w, 1) * 50.0,
            height_span / max(h, 1),
            width_span / max(w, 1),
            stroke_density * 100.0,
            size_var,
            centroid_y / max(h, 1),
            centroid_x / max(w, 1),
            float(h) / max(w, 1),
            float(mask.sum()) / (h * w),
            float(np.std(ink[mask])),
            float(np.percentile(ink[mask], 75) - np.percentile(ink[mask], 25)),
        ],
        dtype=np.float32,
    )
    return feats


def synthesize_handwriting_image(seed: int, size: tuple[int, int] = (400, 120)) -> Image.Image:
    """Generate a simple synthetic handwriting-like image for MLP training."""
    rng = np.random.default_rng(seed)
    w, h = size
    img = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(img)
    n_strokes = int(rng.integers(8, 28))
    y_base = int(rng.integers(h // 4, 3 * h // 4))
    x = int(rng.integers(10, 30))
    slant = float(rng.uniform(-0.3, 0.3))
    for _ in range(n_strokes):
        length = int(rng.integers(20, 90))
        y_wave = int(rng.integers(-8, 8))
        y0 = y_base + y_wave
        y1 = y0 + int(length * slant) + int(rng.integers(-5, 5))
        width = int(rng.integers(1, 4))
        draw.line([(x, y0), (x + length, y1)], fill=int(rng.integers(0, 60)), width=width)
        x += length + int(rng.integers(5, 25))
        if x > w - 40:
            x = int(rng.integers(10, 30))
            y_base += int(rng.integers(18, 32))
    if rng.random() > 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0, 0.8))))
    return img
