"""
Full grading pipeline: OCR → graphology/personality → semantic score → fusion.
"""

from __future__ import annotations

import re
from pathlib import Path

from grade_semantic import get_grading_info, grade_answer
from ocr import get_ocr_info, run_ocr_with_meta
from personality import get_personality_info, predict_traits_from_image


def strip_html(html: str) -> str:
    if not html:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build_feedback(traits: dict, semantic_score: float, adj: float, matched: list, missing: list) -> str:
    parts = []
    if traits["openness"] > 0.65:
        parts.append("Handwriting shows high expressive variation (size and spacing).")
    elif traits["openness"] < 0.35:
        parts.append("Writing is quite uniform — consider varying structure in longer answers.")
    if traits["conscientiousness"] > 0.65:
        parts.append("Strong structure and control in letter forms and baseline.")
    elif traits["conscientiousness"] < 0.35:
        parts.append("Baseline or slant is less regular — review neatness if legibility was an issue.")
    if traits["extraversion"] > 0.65:
        parts.append("Energetic stroke pressure and pace are visible in the sample.")
    if traits["agreeableness"] > 0.65:
        parts.append("Baseline harmony is smooth and even.")
    if traits["neuroticism"] > 0.65:
        parts.append("Tension or irregularity in the script may reflect time pressure during the exam.")
    elif traits["neuroticism"] < 0.35:
        parts.append("The script appears steady with low tension signals.")
    if missing:
        parts.append(f"Consider covering: {', '.join(missing[:5])}.")
    if matched:
        parts.append(f"Strong use of key ideas: {', '.join(matched[:5])}.")
    parts.append(
        f"Knowledge score was {semantic_score:.0f}; presentation adjustment "
        f"{adj:+.1f} points."
    )
    return " ".join(parts)


def run_pipeline(
    image_path: str | Path,
    model_answer_html: str,
    exam_keywords: list[dict] | None = None,
    max_score: float = 100.0,
    personality_weight: float = 0.05,
    skip_ocr: bool = False,
    ocr_text_override: str | None = None,
) -> dict:
    image_path = Path(image_path)
    model_plain = _normalize_whitespace(strip_html(model_answer_html))

    extracted = (ocr_text_override or "").strip()
    ocr_meta: dict = {}
    ocr_error: str | None = None
    if not extracted and not skip_ocr:
        try:
            extracted, ocr_meta = run_ocr_with_meta(image_path)
        except Exception as exc:
            extracted = ""
            ocr_error = str(exc)

    if not extracted:
        from config import OCR_PROVIDER

        if ocr_meta.get("vision_fallback"):
            extracted = (
                "[Cloud vision unavailable — local TrOCR ran but decoded no text. "
                "Check image clarity or retry.]"
            )
        elif OCR_PROVIDER == "groq":
            hint = "GROQ_API_KEY at https://console.groq.com/keys"
            if ocr_error and ("rate limit" in ocr_error.lower() or "429" in ocr_error):
                hint = "Groq rate limit — wait and regrade, or set VISION_FALLBACK_TO_TROCR=1"
            extracted = f"[Groq could not transcribe this image — check {hint}.]"
        elif OCR_PROVIDER in ("ollama", "local"):
            extracted = (
                "[Ollama could not transcribe this image — check Ollama is running, "
                f"run: ollama pull {ocr_meta.get('model', 'moondream')}]"
            )
        else:
            extracted = (
                "[OCR could not read handwriting — use a clear photo of handwritten text, "
                "one page, good lighting.]"
            )

    traits = predict_traits_from_image(image_path)

    grading = grade_answer(
        extracted,
        model_plain,
        max_marks=max_score,
        exam_keywords=exam_keywords,
    )
    semantic_score = round(min(max_score, grading["base_score"]))

    stress_signal = traits["neuroticism"] - 0.5
    personality_adjustment = round(stress_signal * 20 * personality_weight * 10, 1) / 10
    final_score = max(0, min(max_score, round(semantic_score + personality_adjustment)))

    comments = build_feedback(
        traits,
        semantic_score,
        personality_adjustment,
        grading["matched_keywords"],
        grading["missing_keywords"],
    )

    return {
        "extracted_text": extracted,
        "traits": traits,
        "semantic_score": semantic_score,
        "personality_adjustment": personality_adjustment,
        "final_score": final_score,
        "teacher_comments": comments,
        "ocr_error": ocr_error,
        "ocr_meta": ocr_meta,
        "engine": {
            "ocr": {
                **(
                    {}
                    if ocr_meta.get("vision_fallback")
                    else get_ocr_info()
                ),
                **ocr_meta,
            },
            "personality": get_personality_info(),
            "grading": get_grading_info(),
            **({"ocr_error": ocr_error} if ocr_error else {}),
        },
        "grading_details": {
            "cosine_similarity": grading["cosine_similarity"],
            "keyword_coverage": grading["keyword_coverage"],
            "matched_keywords": grading["matched_keywords"],
            "missing_keywords": grading["missing_keywords"],
        },
    }
