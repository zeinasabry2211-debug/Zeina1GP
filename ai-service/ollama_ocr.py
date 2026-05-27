"""
Module 1 — Local vision OCR via Ollama (LLaVA / Llama 3.2 Vision, or your custom model).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT_SEC

logger = logging.getLogger(__name__)

_probe_cache: tuple[float, str | None] | None = None
_PROBE_TTL_SEC = 90

TRANSCRIBE_PROMPT = """Transcribe all readable text in this exam answer image.

Rules:
- Include handwritten and printed text.
- Preserve line breaks between lines or paragraphs.
- Keep spelling mistakes as written (do not correct).
- Ignore arrows, underlines, and decorative marks unless they are letters.
- Output ONLY the transcription, no introduction or commentary.
- Use [unclear] for words you cannot read.
"""


def _base_url() -> str:
    return OLLAMA_BASE_URL.rstrip("/")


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


def _resolve_ollama_model_name() -> str:
    """Use the exact tag Ollama reports (e.g. llama3.2-vision:latest)."""
    target = OLLAMA_MODEL
    for name in _list_local_models():
        if name == target or name.startswith(f"{target}:"):
            return name
    return target


def _ollama_request(path: str, payload: dict, timeout: int | None = None) -> dict:
    url = f"{_base_url()}{path}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    wait = timeout if timeout is not None else OLLAMA_TIMEOUT_SEC
    try:
        with urllib.request.urlopen(req, timeout=wait) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            body = json.loads(exc.read().decode("utf-8"))
            detail = body.get("error") or body.get("message") or ""
        except Exception:
            detail = str(exc)
        if "memory" in detail.lower() or "GiB" in detail:
            raise RuntimeError(
                f"Ollama out of memory for {payload.get('model', OLLAMA_MODEL)}: {detail}. "
                "Close other apps, use a smaller model (ollama pull moondream), or set "
                "OCR_PROVIDER=trocr for finetuned local TrOCR."
            ) from exc
        raise RuntimeError(f"Ollama error ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        if "timed out" in str(reason).lower():
            raise RuntimeError(
                f"Ollama timed out after {wait}s. Use a smaller model or increase OLLAMA_TIMEOUT_SEC."
            ) from exc
        raise RuntimeError(
            f"Cannot reach Ollama at {_base_url()}. Start the Ollama app or run: ollama serve"
        ) from exc


def _list_local_models() -> list[str]:
    url = f"{_base_url()}/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError:
        return []
    names: list[str] = []
    for item in body.get("models") or []:
        name = item.get("name") or item.get("model")
        if name:
            names.append(name)
    return names


def _model_available() -> bool:
    models = _list_local_models()
    if not models:
        return False
    target = OLLAMA_MODEL
    return any(m == target or m.startswith(f"{target}:") for m in models)


def _probe_inference(timeout: int = 90) -> str | None:
    """Quick run to detect RAM / load errors. Returns error text or None if OK."""
    if not _model_available():
        return f"Model '{OLLAMA_MODEL}' not pulled. Run: ollama pull {OLLAMA_MODEL}"
    model = _resolve_ollama_model_name()
    tiny = Image.new("RGB", (64, 64), "white")
    b64 = _image_b64(tiny)
    try:
        _ollama_request(
            "/api/chat",
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": "Reply with OK only.",
                        "images": [b64],
                    }
                ],
                "stream": False,
                "options": {"num_predict": 8},
            },
            timeout=timeout,
        )
        return None
    except RuntimeError as exc:
        return str(exc)


def _probe_inference_cached() -> str | None:
    global _probe_cache
    now = time.perf_counter()
    if _probe_cache is not None and now - _probe_cache[0] < _PROBE_TTL_SEC:
        return _probe_cache[1]
    err = _probe_inference()
    _probe_cache = (now, err)
    return err


def get_ollama_ocr_info() -> dict:
    import os

    models = _list_local_models()
    pulled = _model_available()
    resolved = _resolve_ollama_model_name() if pulled else OLLAMA_MODEL
    # Full probe is slow (moondream ~30–90s). Skip on /health unless OLLAMA_PROBE_ON_HEALTH=1.
    probe_on_health = os.environ.get("OLLAMA_PROBE_ON_HEALTH", "0").strip() in ("1", "true", "yes")
    runtime_error = _probe_inference_cached() if pulled and probe_on_health else None
    inference_ready = pulled and (runtime_error is None if probe_on_health else bool(models))
    return {
        "provider": "ollama",
        "active": "ollama",
        "model": resolved,
        "model_requested": OLLAMA_MODEL,
        "ollama_url": _base_url(),
        "ollama_running": bool(models),
        "model_pulled": pulled,
        "inference_ready": inference_ready,
        "runtime_error": runtime_error,
        "local_models": models[:12],
        "note": "Local vision OCR via Ollama. For IAM finetuned TrOCR use OCR_PROVIDER=trocr.",
    }


def _load_image(image_path: str | Path) -> Image.Image:
    from ocr import _load_rgb_image

    return _load_rgb_image(image_path)


def run_ollama_ocr_with_meta(image_path: str | Path) -> tuple[str, dict]:
    if not _model_available():
        pulled = ", ".join(_list_local_models()[:5]) or "(none)"
        raise RuntimeError(
            f"Ollama model '{OLLAMA_MODEL}' not found. Run: ollama pull {OLLAMA_MODEL}\n"
            f"Currently available: {pulled}"
        )

    image_path = Path(image_path)
    pil_img = _resize_for_api(_load_image(image_path))
    b64 = _image_b64(pil_img)
    t0 = time.perf_counter()

    model = _resolve_ollama_model_name()
    body = _ollama_request(
        "/api/chat",
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": TRANSCRIBE_PROMPT,
                    "images": [b64],
                }
            ],
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 4096},
        },
    )

    text = (body.get("message") or {}).get("content") or ""
    text = text.strip()
    if not text:
        raise RuntimeError("Ollama returned empty transcription for this image.")

    infer_ms = round((time.perf_counter() - t0) * 1000)
    meta = {
        "provider": "ollama",
        "model": model,
        "model_requested": OLLAMA_MODEL,
        "layout": "ollama_vision",
        "line_count": 1,
        "lines_decoded": 1,
        "image_size": list(pil_img.size),
        "ocr_active": "ollama",
        "ocr_infer_ms": infer_ms,
    }
    logger.info(
        "Ollama OCR %s model=%s chars=%s ms=%s",
        image_path,
        model,
        len(text),
        infer_ms,
    )
    return text, meta


def run_ollama_ocr(image_path: str | Path) -> str:
    text, _ = run_ollama_ocr_with_meta(image_path)
    return text
