"""
Module 2 — Semantic grading (Siamese BERT on STS-B + TF-IDF keyword coverage).

Default: fine-tuned BERT in models/zeina/sts_bert/ if present (SEMANTIC_MODEL=auto),
else sentence-transformers/all-MiniLM-L6-v2.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer

from config import (
    SEMANTIC_COSINE_WEIGHT,
    SEMANTIC_FALLBACK_MINILM,
    SEMANTIC_KEYWORD_WEIGHT,
    SEMANTIC_MODEL,
    ZEINA_STS_BERT_DIR,
)

logger = logging.getLogger(__name__)


def _find_sts_bert_dir() -> Path | None:
    """
    Locate Sentence-Transformers export (modules.json).
    Accepts flat copy or zip layout: sts_bert/zeina_sts_bert/modules.json
    """
    root = ZEINA_STS_BERT_DIR
    if not root.is_dir():
        return None
    if (root / "modules.json").is_file():
        return root
    nested = root / "zeina_sts_bert"
    if nested.is_dir() and (nested / "modules.json").is_file():
        return nested
    for child in root.iterdir():
        if child.is_dir() and (child / "modules.json").is_file():
            return child
    return None


def _sts_bert_ready() -> bool:
    return _find_sts_bert_dir() is not None


def _resolve_semantic_source() -> tuple[str, str]:
    """Return (load path or HF id, active label)."""
    mode = SEMANTIC_MODEL
    sts_dir = _find_sts_bert_dir()
    if mode == "finetuned":
        if sts_dir is not None:
            return str(sts_dir), "stsb_bert"
        raise FileNotFoundError(
            f"SEMANTIC_MODEL=finetuned but checkpoint missing at {ZEINA_STS_BERT_DIR}. "
            "Train in Colab (scripts/colab_stsb_bert_finetune.ipynb) and copy export here."
        )
    if mode == "minilm":
        return SEMANTIC_FALLBACK_MINILM, "minilm"
    # auto
    if sts_dir is not None:
        return str(sts_dir), "stsb_bert"
    return SEMANTIC_FALLBACK_MINILM, "minilm"


@lru_cache(maxsize=2)
def _load_model(source_key: str) -> SentenceTransformer:
    return SentenceTransformer(source_key)


def get_model() -> SentenceTransformer:
    source, _ = _resolve_semantic_source()
    return _load_model(source)


def get_grading_info() -> dict:
    source, active = _resolve_semantic_source()
    sts_dir = _find_sts_bert_dir()
    ready = active == "stsb_bert" or active == "minilm"
    note = (
        "Siamese BERT-base fine-tuned on STS-B (cosine loss) + TF-IDF keyword coverage."
        if active == "stsb_bert"
        else "Pretrained MiniLM fallback — place sts_bert export in models/zeina/sts_bert/."
    )
    return {
        "model": source,
        "path": str(sts_dir) if sts_dir else None,
        "active": active,
        "architecture": "siamese_biencoder" if active == "stsb_bert" else "minilm_pretrained",
        "finetuned_available": _sts_bert_ready(),
        "cosine_weight": SEMANTIC_COSINE_WEIGHT,
        "keyword_weight": SEMANTIC_KEYWORD_WEIGHT,
        "status": "ready" if ready else "missing",
        "note": note,
    }


def extract_key_terms(model_answer: str, n: int | None = None) -> list[str]:
    words = re.findall(r"\b[a-zA-Z]{2,}\b", model_answer.lower())
    if not words:
        return []
    top_n = n if n is not None else min(10, len(set(words)))
    top_n = max(1, top_n)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        max_features=top_n,
    )
    try:
        vectorizer.fit([model_answer])
        feature_names = vectorizer.get_feature_names_out()
        scores = vectorizer.transform([model_answer]).toarray().flatten()
        ranked = sorted(zip(feature_names, scores), key=lambda x: x[1], reverse=True)
        return [term for term, _ in ranked[:top_n]]
    except ValueError:
        return list(dict.fromkeys(words))[:top_n]


def merge_exam_keywords(model_answer: str, exam_keywords: list[dict] | None) -> list[tuple[str, float]]:
    """Return (term, weight) pairs from TF-IDF + teacher keywords."""
    terms: list[tuple[str, float]] = []
    seen = set()
    for term in extract_key_terms(model_answer):
        t = term.lower()
        if t not in seen:
            terms.append((t, 1.0))
            seen.add(t)
    if exam_keywords:
        for kw in exam_keywords:
            text = (kw.get("text") or "").strip().lower()
            if text and text not in seen:
                terms.append((text, float(kw.get("weight") or 1.0)))
                seen.add(text)
    return terms


def compute_keyword_coverage(
    student_answer: str, key_terms: list[tuple[str, float]]
) -> tuple[float, list[str], list[str]]:
    if not key_terms:
        return 1.0, [], []
    student_lower = student_answer.lower()
    matched, missing = [], []
    hit_weight = 0.0
    total_weight = 0.0
    for term, weight in key_terms:
        total_weight += weight
        if term in student_lower:
            matched.append(term)
            hit_weight += weight
        else:
            missing.append(term)
    coverage = hit_weight / total_weight if total_weight > 0 else 1.0
    return coverage, matched, missing


def grade_answer(
    student_answer: str,
    model_answer: str,
    max_marks: float = 100.0,
    exam_keywords: list[dict] | None = None,
) -> dict:
    encoder = get_model()
    embeddings = encoder.encode([student_answer, model_answer], convert_to_tensor=True)
    cosine_sim = util.cos_sim(embeddings[0], embeddings[1]).item()
    cosine_sim = float(np.clip(cosine_sim, 0.0, 1.0))

    key_terms = merge_exam_keywords(model_answer, exam_keywords)
    keyword_coverage, matched, missing = compute_keyword_coverage(student_answer, key_terms)

    w_sum = SEMANTIC_COSINE_WEIGHT + SEMANTIC_KEYWORD_WEIGHT
    if w_sum <= 0:
        w_cos, w_kw = 0.7, 0.3
    else:
        w_cos = SEMANTIC_COSINE_WEIGHT / w_sum
        w_kw = SEMANTIC_KEYWORD_WEIGHT / w_sum

    base_score = (w_cos * cosine_sim + w_kw * keyword_coverage) * max_marks

    _, active = _resolve_semantic_source()
    return {
        "cosine_similarity": cosine_sim,
        "keyword_coverage": keyword_coverage,
        "base_score": float(base_score),
        "max_marks": max_marks,
        "matched_keywords": matched,
        "missing_keywords": missing,
        "semantic_active": active,
    }


# Backward compatibility
MODEL_NAME = SEMANTIC_FALLBACK_MINILM
