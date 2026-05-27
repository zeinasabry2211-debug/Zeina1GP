# Zeina1GP — Thesis evaluation report

Generated: 2026-05-26 14:58 UTC

Compare each **primary model** (your system) against **two baselines** per module.

## Module 1 — Handwriting OCR

| Model | CER ↓ | WER ↓ | Exact match ↑ |
|-------|------|------|---------------|
| Finetuned TrOCR + YOLO (Zeina) | 1.0000 | 1.0000 | 0.0000 |
| Zero-shot TrOCR + YOLO | 1.0000 | 1.0000 | 0.0000 |
| Zero-shot TrOCR (projection only) | 0.0509 | 0.1251 | 0.4000 |

Plots: `/content/ai-service/ai-service/evaluation/results/module1_ocr/`

## Module 2 — Semantic similarity (STS-B)

| Model | Pearson ↑ | Spearman ↑ | MAE ↓ |
|-------|------------|-------------|------|
| STS-B BERT (Zeina) | 0.8770 | 0.8749 | 0.1218 |
| MiniLM (pretrained) | 0.8709 | 0.8672 | 0.1373 |
| TF-IDF cosine | 0.7077 | 0.7163 | 0.1822 |

Plots: `/content/ai-service/ai-service/evaluation/results/module2_semantic/`

## Module 3 — Graphology traits (vs IAM rule labels)

| Model | Mean trait Pearson ↑ | MAE ↓ |
|-------|---------------------|------|
| Zeina MLP (graphology) | 0.9840 | 0.0657 |
| Uncalibrated formula | nan | 0.4917 |
| Linear regression | 0.9460 | 0.0474 |

Per-trait CSV: `/content/ai-service/ai-service/evaluation/results/module3_personality/personality_per_trait.csv`

## Thesis wording (suggested)

- **M1:** Report CER/WER on IAM-line; argue finetuned TrOCR + line detection vs zero-shot baselines.
- **M2:** Report Pearson/Spearman on STS-B; primary = Siamese BERT fine-tuned; baselines = MiniLM, TF-IDF.
- **M3:** Report correlation with IAM-calibrated rule labels (calibrator fit on train split); primary = MLP; baselines = uncalibrated formula, ridge regression.
- Production OCR (Groq) can be discussed qualitatively or evaluated separately with API key + `--include-groq` (optional extension).
