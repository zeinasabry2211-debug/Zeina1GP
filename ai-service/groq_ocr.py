"""
Module 1 — Handwriting / document OCR via Groq vision API (Llama 4 Scout).
"""

from __future__ import annotations

import base64
import io
import logging
import time
from pathlib import Path

from PIL import Image

from config import GROQ_API_KEY, GROQ_VISION_MODEL

logger = logging.getLogger(__name__)

TRANSCRIBE_PROMPT = """Transcribe all readable text in this exam answer image.

Rules:
- Include handwritten and printed text.
- Preserve line breaks between lines or paragraphs.
- Keep spelling mistakes as written (do not correct).
- Ignore arrows, underlines, and decorative marks unless they are letters.
- Output ONLY the transcription, no introduction or commentary.
- Use [unclear] for words you cannot read.
"""


def _api_key_configured() -> bool:
    return bool(GROQ_API_KEY and GROQ_API_KEY.strip())


def _resize_for_api(img: Image.Image, max_side: int = 1280) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / max(w, h)
    return img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)


def _image_b64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def get_groq_ocr_info() -> dict:
    return {
        "provider": "groq",
        "active": "groq",
        "model": GROQ_VISION_MODEL,
        "api_key_configured": _api_key_configured(),
        "note": "Fast cloud vision OCR via Groq. Set GROQ_API_KEY in ai-service/.env.",
    }


def _load_image(image_path: str | Path) -> Image.Image:
    from ocr import _load_rgb_image

    return _load_rgb_image(image_path)


def run_groq_ocr_with_meta(image_path: str | Path) -> tuple[str, dict]:
    if not _api_key_configured():
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to ai-service/.env "
            "(https://console.groq.com/keys)"
        )

    try:
        from groq import Groq
    except ImportError as exc:
        raise RuntimeError(
            "Groq client not installed. Run: .venv\\Scripts\\pip install groq"
        ) from exc

    image_path = Path(image_path)
    pil_img = _resize_for_api(_load_image(image_path))
    b64 = _image_b64(pil_img)
    t0 = time.perf_counter()

    client = Groq(api_key=GROQ_API_KEY.strip())
    try:
        response = client.chat.completions.create(
            model=GROQ_VISION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": TRANSCRIBE_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
            temperature=0.1,
            max_completion_tokens=4096,
        )
    except Exception as exc:
        msg = str(exc)
        if "429" in msg or "rate limit" in msg.lower():
            raise RuntimeError(
                f"Groq rate limit: {msg[:200]}. Wait and retry, or set VISION_FALLBACK_TO_TROCR=1."
            ) from exc
        raise RuntimeError(f"Groq vision API error: {msg[:400]}") from exc

    text = (response.choices[0].message.content or "").strip()
    if not text:
        raise RuntimeError("Groq returned empty transcription for this image.")

    infer_ms = round((time.perf_counter() - t0) * 1000)
    meta = {
        "provider": "groq",
        "model": GROQ_VISION_MODEL,
        "layout": "groq_vision",
        "line_count": 1,
        "lines_decoded": 1,
        "image_size": list(pil_img.size),
        "ocr_active": "groq",
        "ocr_infer_ms": infer_ms,
    }
    logger.info(
        "Groq OCR %s model=%s chars=%s ms=%s",
        image_path,
        GROQ_VISION_MODEL,
        len(text),
        infer_ms,
    )
    return text, meta


def run_groq_ocr(image_path: str | Path) -> str:
    text, _ = run_groq_ocr_with_meta(image_path)
    return text
