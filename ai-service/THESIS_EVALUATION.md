# Thesis evaluation — model comparison (3 modules × 2 baselines)

Automated benchmarks for your thesis: **metrics tables**, **CSV exports**, and **PNG figures** under `evaluation/results/`.

---

## Comparison design

| Module | Your model (primary) | Baseline 1 | Baseline 2 | Dataset | Main metrics |
|--------|----------------------|------------|------------|---------|--------------|
| **1 OCR** | Finetuned TrOCR + YOLO | Zero-shot TrOCR + YOLO | Zero-shot TrOCR (projection strips) | [Teklia/IAM-line](https://huggingface.co/datasets/Teklia/IAM-line) test | **CER**, **WER**, exact match |
| **2 Grading** | STS-B fine-tuned BERT | MiniLM (pretrained) | TF-IDF cosine | STS-Benchmark **validation** (scored; GLUE test labels are hidden) | **Pearson**, **Spearman**, **MAE** |
| **3 Graphology** | Zeina MLP | Uncalibrated fixed formula | Ridge regression (16 features) | IAM-line **train** (80/20 split; calibrator fit on train only) | **Pearson** per trait, **MAE** |

**Note:** Production OCR uses **Groq** (cloud). Thesis OCR numbers use **local TrOCR** checkpoints (reproducible without API). Mention Groq separately as deployment choice.

---

## Prerequisites

```powershell
cd C:\Users\DELL\Desktop\Zeina1GP\ai-service
.\.venv\Scripts\pip install matplotlib scipy
```

Checkpoints:

- `models/zeina/trocr/` — Module 1 finetuned
- `models/zeina/sts_bert/.../modules.json` — Module 2 (Colab train)
- `models/zeina/mlp/` + `models/zeina/trait_calibrator.pkl` — Module 3

---

## Run everything (Windows / local)

```powershell
cd C:\Users\DELL\Desktop\Zeina1GP\ai-service
.\.venv\Scripts\python evaluation\run_all.py
```

**Faster OCR-only smoke test** (fewer lines, ~30–60 min on CPU):

```powershell
.\.venv\Scripts\python evaluation\run_all.py --ocr-samples 50
```

**One module only:**

```powershell
.\.venv\Scripts\python evaluation\run_all.py --module 2
.\.venv\Scripts\python evaluation\run_all.py --module 3 --personality-samples 1500
.\.venv\Scripts\python evaluation\run_all.py --skip-ocr
```

---

## Google Colab (GPU recommended for Module 1)

1. Upload `ai-service/` folder or clone repo to Drive.
2. Open `scripts/colab_thesis_evaluation.ipynb`.
3. Runtime → **GPU**.
4. Run all cells — results zip downloads from `evaluation/results/`.

---

## Output files

```
evaluation/results/
  THESIS_EVAL_REPORT.md          ← paste into thesis
  module1_ocr/
    ocr_comparison.csv
    cer_bar.png
    cer_wer_grouped.png
  module2_semantic/
    semantic_comparison.csv
    pearson_bar.png
    scatter_*.png
  module3_personality/
    personality_comparison.csv
    personality_per_trait.csv
    mean_pearson_bar.png
    per_trait_pearson.png
    radar_mean_traits.png
```

---

## Training (what you already did vs what eval trains)

| Item | You train? | Eval uses |
|------|------------|-----------|
| STS-B BERT | Yes (Colab `colab_stsb_bert_finetune.ipynb`) | Saved weights |
| TrOCR finetuned | Yes (zeina-gp / sync) | Saved weights |
| Zeina MLP | Yes (zeina-gp / sync) | Saved weights |
| Linear regression (M3 baseline) | **Trained inside eval** on 80% IAM lines | Fair comparison on same 20% test split |
| Zero-shot TrOCR / TF-IDF | Pretrained / no training | Baselines |

---

## Optional extensions for thesis

1. **Groq OCR** — add API eval on a small held-out image set (cost + quota).
2. **Exam-specific pairs** — build CSV `(student_text, model_answer, human_score)` and add `eval_module2_exam.py`.
3. **Ablation** — fusion weights 0.7/0.3 vs other splits for Module 2 scoring formula.

---

## Citing in thesis (example)

> Module 1 was evaluated on the IAM-line test split (N=…) using Character Error Rate (CER) and Word Error Rate (WER). Module 2 was evaluated on the STS-Benchmark test set using Pearson and Spearman correlation with human similarity judgments. Module 3 was evaluated against IAM-calibrated graphology rule labels using mean Pearson correlation across five handwriting dimensions (Variation, Structure, Energy, Harmony, Tension).
