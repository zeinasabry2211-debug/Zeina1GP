"""
Module 1 — Handwriting OCR with TrOCR (IAM fine-tuned when available).

Pipeline: line detection (YOLO / projection) → crop each box → batched TrOCR per line.
"""

from __future__ import annotations

import io
import logging
import time
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from config import (
    GENERATION_KWARGS,
    OCR_BATCH_SIZE,
    OCR_MODE,
    TROCR_BASE,
    ZEINA_TROCR_DIR,
)
from layout.line_detection import get_line_detector_info, line_crops_from_page
from ocr_preprocess import crop_to_ink, is_page_like, resize_line_for_trocr

logger = logging.getLogger(__name__)


def _trocr_checkpoint_ready() -> bool:
    if not ZEINA_TROCR_DIR.is_dir() or not (ZEINA_TROCR_DIR / "config.json").exists():
        return False
    return (ZEINA_TROCR_DIR / "model.safetensors").exists() or (
        ZEINA_TROCR_DIR / "pytorch_model.bin"
    ).exists()


def _resolve_ocr_source() -> tuple[str, str]:
    """Return (checkpoint path or HF id, active label)."""
    mode = OCR_MODE
    if mode == "finetuned":
        if _trocr_checkpoint_ready():
            return str(ZEINA_TROCR_DIR), "finetuned"
        raise FileNotFoundError(
            f"OCR_MODE=finetuned but checkpoint missing at {ZEINA_TROCR_DIR}. "
            "Run sync_zeina_models.py"
        )
    if mode == "zeroshot":
        return TROCR_BASE, "zeroshot"
    # auto: prefer IAM-trained checkpoint in the app bundle
    if _trocr_checkpoint_ready():
        return str(ZEINA_TROCR_DIR), "finetuned"
    return TROCR_BASE, "zeroshot"


@lru_cache(maxsize=2)
def _load_model(source_key: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = TrOCRProcessor.from_pretrained(source_key)
    model = VisionEncoderDecoderModel.from_pretrained(source_key)
    model.to(device)
    model.eval()
    return processor, model, device, source_key


def get_ocr_info() -> dict:
    from config import OCR_PROVIDER

    if OCR_PROVIDER == "groq":
        from groq_ocr import get_groq_ocr_info

        return get_groq_ocr_info()
    if OCR_PROVIDER == "ollama":
        from ollama_ocr import get_ollama_ocr_info

        return get_ollama_ocr_info()
    if OCR_PROVIDER == "local":
        if _trocr_checkpoint_ready():
            source, active = _resolve_ocr_source()
            return {
                "provider": "trocr",
                "mode": OCR_MODE,
                "active": active,
                "source": source,
                "finetuned_available": True,
                "batch_size": OCR_BATCH_SIZE,
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "line_detection": get_line_detector_info(),
                "note": "Local finetuned TrOCR (IAM checkpoint).",
            }
        from ollama_ocr import get_ollama_ocr_info

        o = get_ollama_ocr_info()
        o["note"] = "No TrOCR weights — using Ollama. Run sync_zeina_models.py for finetuned TrOCR."
        return o

    source, active = _resolve_ocr_source()
    return {
        "provider": "trocr",
        "mode": OCR_MODE,
        "active": active,
        "source": source,
        "finetuned_available": _trocr_checkpoint_ready(),
        "batch_size": OCR_BATCH_SIZE,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "line_detection": get_line_detector_info(),
        "note": "Line boxes → batched TrOCR (one GPU pass per batch of line crops).",
    }


def _load_rgb_image(image_path: str | Path) -> Image.Image:
    path = Path(image_path)
    if path.suffix.lower() == ".pdf":
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise RuntimeError("PDF requires PyMuPDF: pip install pymupdf") from exc
        doc = fitz.open(path)
        if doc.page_count == 0:
            raise ValueError("PDF has no pages")
        page = doc.load_page(0)
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    return Image.open(path).convert("RGB")


def _line_images_for_ocr(pil_img: Image.Image) -> tuple[list[Image.Image], str, dict]:
    cropped = crop_to_ink(pil_img)
    layout_meta: dict = {}

    if is_page_like(cropped):
        line_crops, layout_meta = line_crops_from_page(pil_img)
        if line_crops:
            detector = layout_meta.get("line_detector", "unknown")
            return [resize_line_for_trocr(c) for c in line_crops], f"{detector}_lines", layout_meta

    w, h = cropped.size
    if h > 128:
        n_strips = min(8, max(2, h // 80))
        strip_h = h // n_strips
        strips = [
            resize_line_for_trocr(cropped.crop((0, i * strip_h, w, min(h, (i + 1) * strip_h + 10))))
            for i in range(n_strips)
        ]
        return strips, "strip_fallback", layout_meta

    return [resize_line_for_trocr(cropped)], "single", layout_meta


def _decode_lines_batch(
    processor: TrOCRProcessor,
    model: VisionEncoderDecoderModel,
    device: torch.device,
    line_images: list[Image.Image],
    batch_size: int = OCR_BATCH_SIZE,
) -> list[str]:
    """
    Run TrOCR on many line crops in batched GPU passes (preserves top-to-bottom order).
    """
    if not line_images:
        return []

    texts: list[str] = []
    bs = max(1, batch_size)

    with torch.inference_mode():
        for start in range(0, len(line_images), bs):
            chunk = line_images[start : start + bs]
            inputs = processor(images=chunk, return_tensors="pt")
            pixel_values = inputs.pixel_values.to(device)
            generated_ids = model.generate(pixel_values, **GENERATION_KWARGS)
            batch_texts = processor.batch_decode(generated_ids, skip_special_tokens=True)
            texts.extend(t.strip() for t in batch_texts)

    return texts


def run_ocr(image_path: str | Path) -> str:
    text, _meta = run_ocr_with_meta(image_path)
    return text


def _vision_fallback_meta(primary: str, error: str, meta: dict) -> dict:
    meta["provider"] = "trocr"
    meta["ocr_primary"] = primary
    meta["vision_fallback"] = True
    meta["vision_error"] = error[:500]
    return meta


def _try_cloud_vision_ocr(image_path: str | Path, provider: str) -> tuple[str, dict]:
    from config import VISION_FALLBACK_TO_TROCR

    if provider == "groq":
        from groq_ocr import run_groq_ocr_with_meta

        runner = run_groq_ocr_with_meta
    else:
        raise ValueError(f"Unknown cloud vision provider: {provider}")

    try:
        return runner(image_path)
    except RuntimeError as exc:
        msg = str(exc)
        cloud_fail = (
            "quota" in msg.lower()
            or "429" in msg
            or "rate limit" in msg.lower()
            or "API" in msg
            or "GROQ_API_KEY" in msg
        )
        if VISION_FALLBACK_TO_TROCR and cloud_fail and _trocr_checkpoint_ready():
            logger.warning("%s OCR unavailable (%s); falling back to TrOCR", provider, msg[:120])
            text, meta = _run_trocr_with_meta(image_path)
            return text, _vision_fallback_meta(provider, msg, meta)
        raise


def _try_ollama_with_trocr_fallback(image_path: str | Path) -> tuple[str, dict]:
    from config import VISION_FALLBACK_TO_TROCR
    from ollama_ocr import run_ollama_ocr_with_meta

    try:
        return run_ollama_ocr_with_meta(image_path)
    except RuntimeError as exc:
        if not VISION_FALLBACK_TO_TROCR or not _trocr_checkpoint_ready():
            raise
        logger.warning("Ollama OCR failed (%s); falling back to finetuned TrOCR", str(exc)[:120])
        text, meta = _run_trocr_with_meta(image_path)
        return text, _vision_fallback_meta("ollama", str(exc), meta)


def run_ocr_with_meta(image_path: str | Path) -> tuple[str, dict]:
    from config import OCR_PROVIDER

    if OCR_PROVIDER == "local":
        if _trocr_checkpoint_ready():
            return _run_trocr_with_meta(image_path)
        from ollama_ocr import run_ollama_ocr_with_meta

        return run_ollama_ocr_with_meta(image_path)
    if OCR_PROVIDER == "ollama":
        return _try_ollama_with_trocr_fallback(image_path)
    if OCR_PROVIDER == "groq":
        return _try_cloud_vision_ocr(image_path, "groq")
    if OCR_PROVIDER not in ("trocr", "local"):
        raise ValueError(
            f"Unsupported OCR_PROVIDER={OCR_PROVIDER!r} (use groq, ollama, trocr, or local)"
        )
    return _run_trocr_with_meta(image_path)


def _run_trocr_with_meta(image_path: str | Path) -> tuple[str, dict]:
    source, active = _resolve_ocr_source()
    processor, model, device, _ = _load_model(source)
    pil_img = _load_rgb_image(image_path)
    line_images, layout, layout_meta = _line_images_for_ocr(pil_img)

    t0 = time.perf_counter()
    line_texts = _decode_lines_batch(processor, model, device, line_images, OCR_BATCH_SIZE)
    infer_ms = round((time.perf_counter() - t0) * 1000)

    parts: list[str] = []
    for piece in line_texts:
        if piece and piece not in parts:
            parts.append(piece)

    text = "\n".join(parts).strip()
    meta = {
        "provider": "trocr",
        "layout": layout,
        "line_count": len(line_images),
        "lines_decoded": len(parts),
        "image_size": list(pil_img.size),
        "ocr_active": active,
        "ocr_batch_size": OCR_BATCH_SIZE,
        "ocr_infer_ms": infer_ms,
        **layout_meta,
    }
    logger.info(
        "OCR %s active=%s layout=%s lines=%s batch=%s infer_ms=%s chars=%s",
        image_path,
        active,
        layout,
        len(line_images),
        OCR_BATCH_SIZE,
        infer_ms,
        len(text),
    )
    return text, meta
