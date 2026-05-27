"""
Module 1 — OCR evaluation on IAM-line (Hugging Face).

Primary:  Finetuned TrOCR (Zeina checkpoint)
Baseline 1: Zero-shot TrOCR (microsoft/trocr-base-handwritten)
Baseline 2: Zero-shot TrOCR without YOLO line boxes (projection strips only)

Metrics: CER, WER, exact-match rate (character level after normalize)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import cer, wer  # noqa: E402
from evaluation.plots import bar_compare, grouped_bar  # noqa: E402

RESULTS_DIR = ROOT / "evaluation" / "results" / "module1_ocr"
TRAIT_KEYS = []


def load_iam_lines(max_samples: int, seed: int = 42) -> list[dict]:
    from datasets import load_dataset

    print("Loading Teklia/IAM-line (test split)…")
    ds = load_dataset("Teklia/IAM-line", split="test")
    rows = []
    for i, row in enumerate(ds):
        if i >= max_samples:
            break
        text = (row.get("text") or row.get("sentence") or "").strip()
        img = row.get("image")
        if img is None or not text:
            continue
        if hasattr(img, "convert"):
            img = img.convert("RGB")
        rows.append({"image": img, "reference": text, "id": i})
    print(f"  {len(rows)} lines with ground truth")
    return rows


def _ocr_line_finetuned(img, use_yolo: bool) -> str:
    from PIL import Image

    from config import OCR_BATCH_SIZE, ZEINA_TROCR_DIR
    from ocr import _decode_lines_batch, _load_model
    from ocr_preprocess import crop_to_ink, is_page_like, resize_line_for_trocr

    if not ZEINA_TROCR_DIR.is_dir():
        raise FileNotFoundError(f"Finetuned TrOCR missing at {ZEINA_TROCR_DIR}")

    processor, model, device, _ = _load_model(str(ZEINA_TROCR_DIR))
    pil = img if isinstance(img, Image.Image) else Image.open(img).convert("RGB")

    if use_yolo:
        from layout.line_detection import line_crops_from_page

        line_crops, _, _ = line_crops_from_page(pil)
        line_images = [resize_line_for_trocr(c) for c in line_crops] if line_crops else []
    else:
        cropped = crop_to_ink(pil)
        if is_page_like(cropped) and cropped.size[1] > 64:
            h = cropped.size[1]
            strip_h = max(32, h // 4)
            line_images = [
                resize_line_for_trocr(cropped.crop((0, y, cropped.size[0], min(h, y + strip_h))))
                for y in range(0, h, strip_h)
            ]
        else:
            line_images = [resize_line_for_trocr(cropped)]

    if not line_images:
        line_images = [resize_line_for_trocr(pil)]

    texts = _decode_lines_batch(processor, model, device, line_images, OCR_BATCH_SIZE)
    return " ".join(t.strip() for t in texts if t.strip())


def _ocr_line_zeroshot(img, use_yolo: bool) -> str:
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    from config import GENERATION_KWARGS, OCR_BATCH_SIZE, TROCR_BASE
    from ocr_preprocess import crop_to_ink, is_page_like, resize_line_for_trocr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = TrOCRProcessor.from_pretrained(TROCR_BASE)
    model = VisionEncoderDecoderModel.from_pretrained(TROCR_BASE).to(device).eval()

    pil = img if isinstance(img, Image.Image) else Image.open(img).convert("RGB")
    if use_yolo:
        from layout.line_detection import line_crops_from_page

        line_crops, _, _ = line_crops_from_page(pil)
        line_images = [resize_line_for_trocr(c) for c in line_crops] if line_crops else []
    else:
        cropped = crop_to_ink(pil)
        line_images = [resize_line_for_trocr(cropped)]

    if not line_images:
        line_images = [resize_line_for_trocr(pil)]

    with torch.inference_mode():
        texts = []
        bs = max(1, OCR_BATCH_SIZE)
        for start in range(0, len(line_images), bs):
            chunk = line_images[start : start + bs]
            inputs = processor(images=chunk, return_tensors="pt")
            pixel_values = inputs.pixel_values.to(device)
            ids = model.generate(pixel_values, **GENERATION_KWARGS)
            texts.extend(processor.batch_decode(ids, skip_special_tokens=True))
    return " ".join(t.strip() for t in texts if t.strip())


def evaluate(max_samples: int = 150, seed: int = 42) -> dict:
    os.environ.setdefault("LINE_DETECTOR", "auto")
    rows = load_iam_lines(max_samples, seed)
    if not rows:
        raise RuntimeError("No IAM-line samples loaded")

    models = {
        "Finetuned TrOCR + YOLO (Zeina)": lambda img: _ocr_line_finetuned(img, use_yolo=True),
        "Zero-shot TrOCR + YOLO": lambda img: _ocr_line_zeroshot(img, use_yolo=True),
        "Zero-shot TrOCR (projection only)": lambda img: _ocr_line_zeroshot(img, use_yolo=False),
    }

    per_model: dict[str, list[dict]] = {k: [] for k in models}
    for idx, row in enumerate(rows):
        ref = row["reference"]
        for name, fn in models.items():
            try:
                hyp = fn(row["image"])
            except Exception as exc:
                hyp = ""
                print(f"  [{name}] sample {idx} failed: {exc}")
            per_model[name].append(
                {
                    "id": row["id"],
                    "cer": cer(ref, hyp),
                    "wer": wer(ref, hyp),
                    "exact": float(ref.lower().strip() == hyp.lower().strip()),
                }
            )
        if (idx + 1) % 25 == 0:
            print(f"  OCR progress {idx + 1}/{len(rows)}")

    summary = []
    for name, recs in per_model.items():
        df = pd.DataFrame(recs)
        summary.append(
            {
                "model": name,
                "cer_mean": float(df["cer"].mean()),
                "cer_std": float(df["cer"].std()),
                "wer_mean": float(df["wer"].mean()),
                "wer_std": float(df["wer"].std()),
                "exact_match_rate": float(df["exact"].mean()),
                "n": len(df),
            }
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(summary)
    out_df.to_csv(RESULTS_DIR / "ocr_comparison.csv", index=False)
    with open(RESULTS_DIR / "ocr_comparison.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_sample": per_model}, f, indent=2)

    bar_compare(
        out_df.assign(model=out_df["model"].str.replace(" (Zeina)", "")),
        "cer_mean",
        "Module 1 — Mean CER on IAM-line (lower is better)",
        RESULTS_DIR / "cer_bar.png",
        "CER",
    )
    grouped_bar(
        out_df,
        ["cer_mean", "wer_mean"],
        "Module 1 — CER and WER (IAM-line test)",
        RESULTS_DIR / "cer_wer_grouped.png",
    )
    print(out_df.to_string(index=False))
    return {"summary": summary, "results_dir": str(RESULTS_DIR)}


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--max-samples", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    evaluate(args.max_samples, args.seed)
