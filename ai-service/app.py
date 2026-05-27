"""
FastAPI AI engine for Zeina1GP — exposes POST /grade for the Node backend.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from grade_semantic import get_grading_info, get_model as _load_semantic_model
from ocr import get_ocr_info
from personality import get_personality_info
from pipeline import run_pipeline

app = FastAPI(title="Zeina1GP AI Engine", version="1.1.0")


class KeywordItem(BaseModel):
    text: str
    weight: float = 1.0


class GradeRequest(BaseModel):
    image_path: str = Field(..., description="Absolute or relative path to uploaded image")
    model_answer_text: str = ""
    keywords: list[KeywordItem] = Field(default_factory=list)
    max_score: float = 100.0
    personality_weight: float = 0.05
    skip_ocr: bool = False
    ocr_text: str | None = None


@app.get("/health")
def health():
    grading_info = get_grading_info()
    try:
        _load_semantic_model()
        grading_info["status"] = "ready"
    except Exception as exc:
        grading_info["status"] = f"error: {exc}"
    return {
        "status": "ok",
        "ocr": get_ocr_info(),
        "personality": get_personality_info(),
        "grading": grading_info,
        "pipeline_note": (
            "Module 1: OCR (OCR_PROVIDER). "
            "Module 2: STS-B fine-tuned BERT + keyword coverage. "
            "Module 3: graphology MLP."
        ),
    }


@app.post("/grade")
def grade_submission(body: GradeRequest):
    path = Path(body.image_path)
    if not path.is_file():
        raise HTTPException(status_code=400, detail=f"Image not found: {path}")

    try:
        result = run_pipeline(
            path,
            body.model_answer_text,
            exam_keywords=[k.model_dump() for k in body.keywords],
            max_score=body.max_score,
            personality_weight=body.personality_weight,
            skip_ocr=body.skip_ocr,
            ocr_text_override=body.ocr_text,
        )
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("AI_PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
