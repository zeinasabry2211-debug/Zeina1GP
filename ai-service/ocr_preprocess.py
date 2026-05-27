"""
Prepare exam photos for TrOCR (trained on IAM single-line crops).
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def crop_to_ink(pil_img: Image.Image, pad: int = 12) -> Image.Image:
    """Trim large white margins around handwriting."""
    arr = np.asarray(pil_img.convert("L"), dtype=np.float32) / 255.0
    ink = 1.0 - arr
    mask = ink > 0.35
    if not mask.any():
        return pil_img
    ys, xs = np.where(mask)
    y0, y1 = max(0, int(ys.min()) - pad), min(arr.shape[0], int(ys.max()) + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(arr.shape[1], int(xs.max()) + pad)
    return pil_img.crop((x0, y0, x1, y1))


def segment_handwriting_lines(
    pil_img: Image.Image,
    *,
    min_line_h: int = 10,
    ink_threshold: float = 0.28,
    proj_ratio: float = 0.05,
    pad_y: int = 8,
) -> list[Image.Image]:
    """Split a page into horizontal line crops using ink projection."""
    arr = np.asarray(pil_img.convert("L"), dtype=np.float32) / 255.0
    ink = 1.0 - arr
    mask = ink > ink_threshold
    proj = mask.sum(axis=1)
    if proj.max() <= 0:
        return []

    thresh = max(1.0, float(proj.max()) * proj_ratio)
    spans: list[tuple[int, int]] = []
    in_line = False
    start = 0
    for y, val in enumerate(proj):
        if val >= thresh and not in_line:
            in_line = True
            start = y
        elif val < thresh and in_line:
            in_line = False
            if y - start >= min_line_h:
                spans.append((start, y))
    if in_line and len(proj) - start >= min_line_h:
        spans.append((start, len(proj)))

    crops: list[Image.Image] = []
    for y0, y1 in spans:
        crops.append(
            pil_img.crop((0, max(0, y0 - pad_y), pil_img.width, min(pil_img.height, y1 + pad_y)))
        )
    return crops


def is_page_like(pil_img: Image.Image) -> bool:
    w, h = pil_img.size
    if w <= 0 or h <= 0:
        return False
    return h / w > 0.35 or h > 180


def resize_line_for_trocr(pil_img: Image.Image, target_h: int = 64) -> Image.Image:
    w, h = pil_img.size
    if h <= 0:
        return pil_img
    if h == target_h:
        return pil_img
    new_w = max(32, int(w * target_h / h))
    return pil_img.resize((new_w, target_h), Image.Resampling.LANCZOS)
