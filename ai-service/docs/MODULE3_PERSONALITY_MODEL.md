# Module 3 — Personality / Graphology Model

Documentation for the **handwriting → personality traits** component of the Zeina AI service.

---

## Part 1 — Implementation, preprocessing, and pipeline

*(No evaluation results in this section.)*

### 1.1 Role in the system

Module 3 maps a **handwriting image** to five trait scores in **[0, 1]** (Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism — displayed in thesis plots as Variation, Structure, Energy, Harmony, Tension). In production, traits inform a small **presentation adjustment** to the semantic grade (`pipeline.py`).

### 1.2 Pipeline overview

```
Handwriting image (PIL / file path)
    → graphology.py: 16-D feature vector
    → trait_rules.py: rule-based scores (+ optional IAM calibrator)
    → [Production] rule labels OR [Eval] ML models predict same 5 traits from features
```

### 1.3 Feature extraction (`graphology.py`)

**Input preprocessing**

- Convert image to **grayscale** (`L`), pixels scaled to **float32 [0, 1]** (`/ 255`).
- Ink mask: `ink = 1 - gray`; stroke pixels where `ink > 0.35`.

**16 features** (fixed order; no learned CNN in this path):

| Index | Feature | Description |
|-------|---------|-------------|
| 0 | Writing speed proxy | Heuristic 20–80 from stroke density + ink ratio |
| 1 | Ink ratio | Mask density × 10 |
| 2 | Slant | Std of row-wise horizontal centroids |
| 3 | Pressure | Mean ink on strokes × 5 |
| 4 | Spacing | Mean horizontal gap between ink runs (normalized) |
| 5 | Baseline variance | Row centroid std (normalized) |
| 6–7 | Height / width span | Relative to image size |
| 8 | Stroke density | Edge magnitude sum |
| 9 | Size variability | CV of horizontal ink run lengths |
| 10–11 | Centroids | y, x normalized by H, W |
| 12 | Aspect ratio | H / W |
| 13 | Ink fraction | Mask pixel count / area |
| 14–15 | Intensity std, IQR | On stroke pixels |

**No sklearn scaling** on features for tree models; **StandardScaler** on features for the MLP only.

### 1.4 Rule labels and calibration (`trait_rules.py`)

**Ground truth for thesis evaluation** (not external psychometric labels):

1. Per-feature **percentile normalization** (2nd–98th on train): map each of 16 features to [0, 1].
2. **TRAIT_SIGNALS**: weighted sums of normalized features per trait.
3. Per-trait percentile mapping → final score in [0, 1].

`TraitCalibrator` is fit on **train split only**; test labels use the same calibrator (no leakage).

### 1.5 Models compared (thesis evaluation)

| Model | Implementation | Training inputs | Preprocessing at train/infer |
|--------|----------------|-----------------|------------------------------|
| **Zeina MLP** | `PersonalityMLP` 16→128→64→32→5, Sigmoid | 16 features, rule labels | `StandardScaler` (X), `MinMaxScaler` (Y); tuned lr/dropout/batch |
| **LightGBM (tuned)** | `MultiOutputRegressor(LGBMRegressor)` | Raw 16 features | None; hyperparams from `hyperparams.json` |
| **XGBoost (tuned)** | 5× `XGBRegressor` (JSON per trait) | Raw 16 features | None |
| **CatBoost (tuned)** | 5× `CatBoostRegressor` (`.cbm` per trait) | Raw 16 features | None |

**Hyperparameter tuning** (`personality_tune.py`):

- Boosters: `RandomizedSearchCV` (proxy target = mean of 5 traits, then apply best params to all outputs).
- MLP: small grid over learning rate, weight decay, batch size, dropout.
- Saved: `models/zeina/personality_boosting/hyperparams.json`.

**Post-predict:** all models clip predictions to **[0, 1]**.

### 1.6 Artifacts on disk

| Path | Content |
|------|---------|
| `models/zeina/mlp/` | `mlp_best.pt`, `scaler.pkl`, `target_scaler.pkl` |
| `models/zeina/personality_boosting/` | `lightgbm.pkl`, `xgb_models/trait_*.json`, `catboost_models/trait_*.cbm`, `trait_calibrator.pkl`, `hyperparams.json` |
| `data/iam_train_features/features_all.npz` | Cached IAM feature matrix |

### 1.7 Dataset (evaluation)

- **Teklia/IAM-line** train split: [Hugging Face IAM-line](https://huggingface.co/datasets/Teklia/IAM-line) (~6,482 line images).
- One row per line image → 16 features; 80/20 train/test split (`seed=42`).
- Loader: `evaluation/iam_features.py` (optional `--refresh-cache`).

### 1.8 Key files

| File | Role |
|------|------|
| `graphology.py` | Feature extraction |
| `trait_rules.py` | Rules + calibrator |
| `personality.py` | Production inference (MLP + rules) |
| `personality_boosting.py` | Train/load LGBM, XGB, CatBoost |
| `personality_mlp_train.py` | Train/load MLP |
| `personality_tune.py` | Hyperparameter search |
| `evaluation/eval_module3_personality.py` | Full comparison + plots |
| `evaluation/plot_results.py` | Regenerate figures from CSV |

### 1.9 Commands

```bash
# Full eval (cached features, saved tuned models)
python evaluation/eval_module3_personality.py --full

# Tune + retrain all models
python evaluation/eval_module3_personality.py --full --tune --tune-trials 16

# Train only
python scripts/train_personality_boosting.py --full --tune

# Regenerate plots only
python evaluation/plot_results.py --module 3
```

---

## Part 2 — Results, comparisons, and figures

**Setup:** 6,482 IAM lines; test n = 1,297 (20%). Labels = IAM-calibrated rule scores. Classification = high/low per trait using **train median** threshold.

> High metrics are expected because ML models approximate the same rule-based mapping from the 16 features. Use these results for **relative model comparison**, not as validation of real personality from handwriting alone.

### 2.1 Regression results

| Model | Pearson | Mean trait Pearson | MAE | RMSE | R² |
|--------|---------|-------------------|-----|------|-----|
| CatBoost (tuned) | **0.9996** | **0.9996** | **0.0046** | 0.0073 | 0.9991 |
| XGBoost (tuned) | 0.9982 | 0.9982 | 0.0102 | 0.0149 | 0.9964 |
| LightGBM (tuned) | 0.9982 | 0.9981 | 0.0102 | 0.0153 | 0.9962 |
| Zeina MLP (graphology) | 0.9956 | 0.9955 | 0.0187 | 0.0267 | 0.9885 |

**Best:** CatBoost (tuned) on all regression metrics.

CSV: `evaluation/results/module3_personality/personality_comparison.csv`  
Per-trait Pearson: `personality_per_trait.csv`  
Hyperparameters: `hyperparams.json`

### 2.2 Classification results (median split)

| Model | Accuracy | ROC-AUC | F1 |
|--------|----------|---------|-----|
| CatBoost (tuned) | **0.994** | **0.9998** | **0.993** |
| XGBoost (tuned) | 0.985 | 0.9991 | 0.984 |
| LightGBM (tuned) | 0.984 | 0.9992 | 0.984 |
| Zeina MLP (graphology) | 0.978 | 0.9984 | 0.978 |

CSV: `evaluation/results/module3_personality/classification/classification_per_trait.csv`  
Summary: `classification_summary.csv`

### 2.3 Main comparison bar charts

| Figure | Description |
|--------|-------------|
| **Regression — all models** | `models_comparison_regression.png` |
| **Classification — all models** | `classification/models_comparison_classification.png` |
| **Regression + classification overview** | `models_comparison_all_metrics.png` |

![Regression comparison](../evaluation/results/module3_personality/models_comparison_regression.png)

![Classification comparison](../evaluation/results/module3_personality/classification/models_comparison_classification.png)

### 2.4 Individual metric bar charts

**Regression** (`evaluation/results/module3_personality/`):

- `pearson_bar.png`, `mean_trait_pearson_bar.png`, `mae_bar.png`, `spearman_bar.png`, `r2_bar.png`
- `per_trait_pearson.png` — grouped bars per graphology dimension

**Classification** (`evaluation/results/module3_personality/classification/`):

- `accuracy_mean_bar.png`, `roc_auc_mean_bar.png`, `f1_mean_bar.png`
- `accuracy_bar.png`, `roc_auc_bar.png` (legacy names from eval run)

### 2.5 Curve and profile plots

| Type | Files |
|------|--------|
| **Radar — mean trait profiles** | `radar_mean_traits.png` |
| **Radar — per-trait Pearson by model** | `radar_per_trait_pearson.png` |
| **ROC curves** (per model, 5 traits) | `classification/roc_*.png` |
| **Confusion matrices** (per model, 5 traits) | `classification/confusion_*.png` |

ROC/confusion use binary labels: trait ≥ train median → “High”, else “Low”.

### 2.6 Tuned hyperparameters (reference)

| Model | Selected settings |
|--------|-------------------|
| LightGBM | 600 trees, lr=0.05, 31 leaves, subsample=0.7, λ=0.5 |
| XGBoost | 600 trees, lr=0.1, depth=4, subsample=1.0, λ=0.1 |
| CatBoost | 1200 iterations, lr=0.05, depth=6, subsample=0.95 |
| MLP | lr=5e-4, weight_decay=1e-3, batch=48, dropout 0.15/0.1 |

Full JSON: `models/zeina/personality_boosting/hyperparams.json` (copy in results folder).

### 2.7 Figure inventory

Run `python evaluation/plot_results.py --module 3` to refresh all bar charts from CSV. Manifest: `evaluation/results/module3_personality/plots_manifest.json`.

**Minimum set for thesis:**

1. `models_comparison_regression.png`
2. `classification/models_comparison_classification.png`
3. `per_trait_pearson.png`
4. `radar_mean_traits.png`
5. One ROC grid (e.g. `classification/roc_CatBoost_tuned.png`)
6. One confusion grid (e.g. `classification/confusion_CatBoost_tuned.png`)

---

## References

- IAM-line dataset: [Teklia/IAM-line](https://huggingface.co/datasets/Teklia/IAM-line)
- Graphology feature design: see `trait_rules.py` (`TRAIT_SIGNALS`) and project graphology literature notes
