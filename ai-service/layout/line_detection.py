"""
Text line detection for document photos.

Backends:
  - yolo: YOLOv8 object detector (class: text_line) — train with scripts/train_yolo_line_detector.py
  - projection: ink horizontal projection (fallback, no extra weights)
  - auto: yolo if weights exist, else projection
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from config import LINE_DETECTOR, LINE_YOLO_CONF, LINE_YOLO_WEIGHTS
from ocr_preprocess import crop_to_ink, is_page_like, segment_handwriting_lines

logger = logging.getLogger(__name__)

# Single class for YOLO training/inference
LINE_CLASS_NAME = "text_line"


@dataclass(frozen=True)
class LineBox:
    """Axis-aligned box in pixel coordinates (x0, y0, x1, y1)."""

    x0: int
    y0: int
    x1: int
    y1: int
    confidence: float = 1.0
    source: str = "unknown"

    @property
    def height(self) -> int:
        return max(0, self.y1 - self.y0)

    @property
    def width(self) -> int:
        return max(0, self.x1 - self.x0)

    def crop(self, pil_img: Image.Image, pad: int = 4) -> Image.Image:
        w, h = pil_img.size
        return pil_img.crop(
            (
                max(0, self.x0 - pad),
                max(0, self.y0 - pad),
                min(w, self.x1 + pad),
                min(h, self.y1 + pad),
            )
        )


def _resolve_detector_mode() -> str:
    mode = LINE_DETECTOR.lower()
    if mode == "auto":
        return "yolo" if LINE_YOLO_WEIGHTS.is_file() else "projection"
    return mode


def get_line_detector_info() -> dict:
    mode = _resolve_detector_mode()
    return {
        "configured": LINE_DETECTOR,
        "active": mode,
        "weights": str(LINE_YOLO_WEIGHTS) if mode == "yolo" else None,
        "weights_ready": LINE_YOLO_WEIGHTS.is_file(),
        "class": LINE_CLASS_NAME,
        "conf_threshold": LINE_YOLO_CONF,
    }


def _boxes_from_projection(pil_img: Image.Image) -> list[LineBox]:
    """Projection-based line spans (legacy fallback)."""
    crops = segment_handwriting_lines(pil_img)
    boxes: list[LineBox] = []
    w, h = pil_img.size
    # segment_handwriting_lines returns crops but we need coords — re-run logic inline
    import numpy as np

    arr = np.asarray(pil_img.convert("L"), dtype=np.float32) / 255.0
    ink = 1.0 - arr
    mask = ink > 0.28
    proj = mask.sum(axis=1)
    if proj.max() <= 0:
        return []
    thresh = max(1.0, float(proj.max()) * 0.05)
    spans: list[tuple[int, int]] = []
    in_line = False
    start = 0
    for y, val in enumerate(proj):
        if val >= thresh and not in_line:
            in_line = True
            start = y
        elif val < thresh and in_line:
            in_line = False
            if y - start >= 10:
                spans.append((start, y))
    if in_line and len(proj) - start >= 10:
        spans.append((start, len(proj)))

    pad_y = 8
    for y0, y1 in spans:
        boxes.append(
            LineBox(
                x0=0,
                y0=max(0, y0 - pad_y),
                x1=w,
                y1=min(h, y1 + pad_y),
                confidence=1.0,
                source="projection",
            )
        )
    return boxes


_yolo_model = None


def _load_yolo():
    global _yolo_model
    if _yolo_model is not None:
        return _yolo_model
    if not LINE_YOLO_WEIGHTS.is_file():
        raise FileNotFoundError(
            f"YOLO line weights not found: {LINE_YOLO_WEIGHTS}\n"
            "Train: .venv\\Scripts\\python scripts/train_yolo_line_detector.py"
        )
    from ultralytics import YOLO

    _yolo_model = YOLO(str(LINE_YOLO_WEIGHTS))
    logger.info("Loaded line detector YOLO from %s", LINE_YOLO_WEIGHTS)
    return _yolo_model


def _boxes_from_yolo(pil_img: Image.Image) -> list[LineBox]:
    model = _load_yolo()
    import numpy as np

    arr = np.asarray(pil_img.convert("RGB"))
    results = model.predict(
        source=arr,
        conf=LINE_YOLO_CONF,
        verbose=False,
        max_det=50,
    )
    boxes: list[LineBox] = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            xyxy = box.xyxy[0].tolist()
            conf = float(box.conf[0]) if box.conf is not None else 1.0
            x0, y0, x1, y1 = (int(v) for v in xyxy)
            bw, bh = x1 - x0, y1 - y0
            if bw < 20 or bh < 8:
                continue
            boxes.append(
                LineBox(x0=x0, y0=y0, x1=x1, y1=y1, confidence=conf, source="yolo")
            )
    return boxes


def _merge_overlapping_boxes(boxes: list[LineBox], iou_thresh: float = 0.5) -> list[LineBox]:
    """Simple NMS by vertical overlap — keep higher confidence."""
    if len(boxes) <= 1:
        return boxes
    sorted_boxes = sorted(boxes, key=lambda b: b.confidence, reverse=True)
    kept: list[LineBox] = []
    for cand in sorted_boxes:
        overlap = False
        for k in kept:
            y_overlap = max(0, min(cand.y1, k.y1) - max(cand.y0, k.y0))
            min_h = min(cand.height, k.height) or 1
            if y_overlap / min_h > iou_thresh:
                overlap = True
                break
        if not overlap:
            kept.append(cand)
    return kept


def detect_text_lines(pil_img: Image.Image, *, crop_margins: bool = True) -> tuple[list[LineBox], str]:
    """
    Detect handwriting/text lines top-to-bottom.

    Returns (sorted boxes, detector name).
    """
    work = crop_to_ink(pil_img) if crop_margins else pil_img.convert("RGB")
    mode = _resolve_detector_mode()

    if mode == "yolo":
        try:
            boxes = _boxes_from_yolo(work)
            if not boxes:
                logger.warning("YOLO found no lines; falling back to projection")
                boxes = _boxes_from_projection(work)
                mode = "projection_fallback"
            else:
                boxes = _merge_overlapping_boxes(boxes)
                # YOLO trained on synthetic IAM stacks — real notebook pages may get 1–2 boxes
                if is_page_like(work):
                    min_expected = max(3, work.size[1] // 100)
                    if len(boxes) < min_expected:
                        proj = _boxes_from_projection(work)
                        if len(proj) > len(boxes):
                            logger.warning(
                                "YOLO found %d lines on page (expected ~%d); using projection (%d)",
                                len(boxes),
                                min_expected,
                                len(proj),
                            )
                            boxes = proj
                            mode = "yolo_projection_fallback"
        except Exception as exc:
            logger.warning("YOLO line detection failed (%s); using projection", exc)
            boxes = _boxes_from_projection(work)
            mode = "projection_fallback"
    else:
        boxes = _boxes_from_projection(work)
        mode = "projection"

    boxes = sorted(boxes, key=lambda b: (b.y0, b.x0))
    return boxes, mode


def line_crops_from_page(pil_img: Image.Image) -> tuple[list[Image.Image], dict]:
    """Full pipeline: detect lines → crop → return PIL crops + metadata."""
    work = crop_to_ink(pil_img)
    boxes, detector = detect_text_lines(work, crop_margins=False)
    crops = [b.crop(work) for b in boxes]
    meta = {
        "line_detector": detector,
        "line_count": len(boxes),
        "boxes": [
            {
                "x0": b.x0,
                "y0": b.y0,
                "x1": b.x1,
                "y1": b.y1,
                "confidence": round(b.confidence, 3),
            }
            for b in boxes
        ],
    }
    return crops, meta
