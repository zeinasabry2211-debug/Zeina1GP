"""
Module 2 — Semantic similarity evaluation on STS-Benchmark test split.

Primary:  STS-B fine-tuned BERT (models/zeina/sts_bert)
Baseline 1: Pretrained MiniLM (all-MiniLM-L6-v2)
Baseline 2: TF-IDF cosine similarity (lexical baseline)

Metrics: Pearson, Spearman, MAE, RMSE vs human similarity (0–1)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import regression_metrics  # noqa: E402
from evaluation.plots import bar_compare, models_comparison_grouped, scatter_pred_true  # noqa: E402
from grade_semantic import _find_sts_bert_dir  # noqa: E402
from sentence_transformers import SentenceTransformer, util  # noqa: E402

RESULTS_DIR = ROOT / "evaluation" / "results" / "module2_semantic"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"


def load_stsb_test() -> tuple[list[str], list[str], np.ndarray]:
    """STS-B GLUE test labels are hidden (-1); use validation split for scored eval."""
    from datasets import load_dataset

    ds = load_dataset("glue", "stsb", split="validation")
    s1, s2, scores = [], [], []
    for row in ds:
        sc = float(row["label"])
        if sc < 0:
            continue
        s1.append(row["sentence1"])
        s2.append(row["sentence2"])
        scores.append(sc / 5.0)
    return s1, s2, np.array(scores, dtype=float)


def embed_cosine(model: SentenceTransformer, s1: list[str], s2: list[str]) -> np.ndarray:
    e1 = model.encode(s1, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    e2 = model.encode(s2, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    sims = []
    for a, b in zip(e1, e2):
        sims.append(float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), 0, 1)))
    return np.array(sims)


def tfidf_cosine(s1: list[str], s2: list[str]) -> np.ndarray:
    vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=8000)
    all_text = s1 + s2
    vec.fit(all_text)
    sims = []
    for a, b in zip(s1, s2):
        va = vec.transform([a])
        vb = vec.transform([b])
        sim = (va @ vb.T).toarray()[0, 0]
        sims.append(float(np.clip(sim, 0, 1)))
    return np.array(sims)


def evaluate() -> dict:
    s1, s2, y_true = load_stsb_test()
    print(f"STS-B validation pairs (scored): {len(y_true)}")

    sts_dir = _find_sts_bert_dir()
    if sts_dir is None:
        raise FileNotFoundError("STS-B BERT not found — train with colab_stsb_bert_finetune.ipynb first")

    models = {
        "STS-B BERT (Zeina)": SentenceTransformer(str(sts_dir)),
        "MiniLM (pretrained)": SentenceTransformer(MINILM),
    }

    summary = []
    for name, model in models.items():
        y_pred = embed_cosine(model, s1, s2)
        m = regression_metrics(y_true, y_pred)
        m["model"] = name
        summary.append(m)
        scatter_pred_true(
            y_true,
            y_pred,
            f"{name} — predicted vs human similarity",
            RESULTS_DIR / f"scatter_{name.split()[0].lower()}.png",
        )

    y_tfidf = tfidf_cosine(s1, s2)
    m = regression_metrics(y_true, y_tfidf)
    m["model"] = "TF-IDF cosine"
    summary.append(m)
    scatter_pred_true(y_true, y_tfidf, "TF-IDF — predicted vs human", RESULTS_DIR / "scatter_tfidf.png")

    df = pd.DataFrame(summary)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "semantic_comparison.csv", index=False)
    with open(RESULTS_DIR / "semantic_comparison.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    for metric in ("pearson", "spearman", "mae"):
        bar_compare(
            df,
            metric,
            f"Module 2 — {metric.upper()} on STS-B validation (Pearson/Spearman higher; MAE lower)",
            RESULTS_DIR / f"{metric}_bar.png",
            metric.upper(),
        )

    models_comparison_grouped(
        df,
        ["pearson", "spearman", "mae"],
        "Module 2 — Model comparison (STS-B validation)",
        RESULTS_DIR / "models_comparison_grouped.png",
        ylabels={"pearson": "Pearson r", "spearman": "Spearman ρ", "mae": "MAE"},
        higher_is_better={"pearson": True, "spearman": True, "mae": False},
    )

    print(df[["model", "pearson", "spearman", "mae", "rmse", "n"]].to_string(index=False))
    return {"summary": summary, "results_dir": str(RESULTS_DIR)}


if __name__ == "__main__":
    evaluate()
