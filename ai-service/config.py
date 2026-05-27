"""
Paths and model selection for Zeina1GP AI engine.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

AI_ROOT = Path(__file__).resolve().parent
load_dotenv(AI_ROOT / ".env")
MODELS_DIR = AI_ROOT / "models"
LOCAL_MLP_DIR = MODELS_DIR
ZEINA_MLP_DIR = MODELS_DIR / "zeina" / "mlp"
ZEINA_TROCR_DIR = MODELS_DIR / "zeina" / "trocr"
ZEINA_STS_BERT_DIR = MODELS_DIR / "zeina" / "sts_bert"

# Module 2 semantic grading: auto | finetuned | minilm
SEMANTIC_MODEL = os.environ.get("SEMANTIC_MODEL", "auto").lower()
SEMANTIC_FALLBACK_MINILM = "sentence-transformers/all-MiniLM-L6-v2"
SEMANTIC_COSINE_WEIGHT = float(os.environ.get("SEMANTIC_COSINE_WEIGHT", "0.7"))
SEMANTIC_KEYWORD_WEIGHT = float(os.environ.get("SEMANTIC_KEYWORD_WEIGHT", "0.3"))

_DEFAULT_ZEINA_RESULTS = Path(
    r"C:\Users\DELL\Documents\GitHub\zeina-gp\project copy\zeina_results"
)
ZEINA_RESULTS_DIR = Path(os.environ.get("ZEINA_RESULTS_DIR", str(_DEFAULT_ZEINA_RESULTS)))

ZEINA_SOURCE_TROCR = ZEINA_RESULTS_DIR / "checkpoints" / "module1_trocr_best_model"
ZEINA_SOURCE_MLP = ZEINA_RESULTS_DIR / "checkpoints" / "module3_mlp"
ZEINA_LINE_YOLO_DIR = MODELS_DIR / "zeina" / "line_yolo"
ZEINA_SOURCE_LINE_YOLO = ZEINA_RESULTS_DIR / "checkpoints" / "line_yolo" / "weights" / "best.pt"

LINE_DETECTOR = os.environ.get("LINE_DETECTOR", "auto").lower()
LINE_YOLO_WEIGHTS = Path(
    os.environ.get("LINE_YOLO_WEIGHTS", str(ZEINA_LINE_YOLO_DIR / "weights" / "best.pt"))
)
LINE_YOLO_CONF = float(os.environ.get("LINE_YOLO_CONF", "0.25"))

# Module 1 OCR: groq | ollama | trocr | local (TrOCR if weights else Ollama)
OCR_PROVIDER = os.environ.get("OCR_PROVIDER", "groq").lower()

# Groq vision (https://console.groq.com)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_VISION_MODEL = os.environ.get(
    "GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct"
).strip()

# Ollama local vision (https://ollama.com)
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip()
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "moondream").strip()
OLLAMA_TIMEOUT_SEC = max(30, int(os.environ.get("OLLAMA_TIMEOUT_SEC", "600")))

# Fall back to finetuned TrOCR when Ollama fails
VISION_FALLBACK_TO_TROCR = os.environ.get("VISION_FALLBACK_TO_TROCR", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)

# Legacy TrOCR settings (only when OCR_PROVIDER=trocr)
OCR_MODE = os.environ.get("OCR_MODE", "auto").lower()  # auto | zeroshot | finetuned
OCR_BATCH_SIZE = max(1, int(os.environ.get("OCR_BATCH_SIZE", "8")))

PERSONALITY_MODE = os.environ.get("PERSONALITY_MODE", "auto").lower()

TROCR_BASE = "microsoft/trocr-base-handwritten"
GENERATION_KWARGS = {
    "max_length": 64,
    "num_beams": 5,
    "early_stopping": True,
}
