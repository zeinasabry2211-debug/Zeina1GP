"""
Module 3 — Graphology personality evaluation on IAM-line images.

Ground truth: IAM-calibrated rule labels; calibrator fit on train split only (80%).
Primary:     Zeina MLP (models/zeina/mlp)
Baseline 1:  Uncalibrated fixed formula (no IAM percentile calibration)
Baseline 2:  Ridge regression on 16 features (trained on train labels, test 20%)

Metrics: Pearson / MAE per trait + mean Pearson
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import per_trait_pearson, regression_metrics  # noqa: E402
from evaluation.plots import bar_compare, radar_trait_comparison  # noqa: E402
from graphology import extract_features_from_pil  # noqa: E402
from personality import PersonalityMLP, TRAIT_KEYS, _zeina_ready  # noqa: E402
from trait_rules import TraitCalibrator, traits_from_features, traits_uncalibrated  # noqa: E402

RESULTS_DIR = ROOT / "evaluation" / "results" / "module3_personality"
DISPLAY_TRAITS = ["Variation", "Structure", "Energy", "Harmony", "Tension"]


def load_iam_features(max_samples: int) -> tuple[np.ndarray, list[int]]:
    from datasets import load_dataset

    ds = load_dataset("Teklia/IAM-line", split="train")
    features, ids = [], []
    for i, row in enumerate(ds):
        if len(features) >= max_samples:
            break
        img = row.get("image")
        if img is None:
            continue
        if hasattr(img, "convert"):
            img = img.convert("RGB")
        features.append(extract_features_from_pil(img))
        ids.append(i)
    return np.vstack(features), ids


def labels_from_calibrator(features: np.ndarray, calibrator: TraitCalibrator) -> np.ndarray:
    out = []
    for i in range(len(features)):
        out.append(traits_from_features(features[i], calibrator=calibrator))
    return np.vstack(out)


def predict_uncalibrated(features: np.ndarray) -> np.ndarray:
    return np.vstack([traits_uncalibrated(features[i]) for i in range(len(features))])


def predict_zeina_mlp(features: np.ndarray) -> np.ndarray:
    from config import ZEINA_MLP_DIR

    ckpt = torch.load(ZEINA_MLP_DIR / "mlp_best.pt", map_location="cpu", weights_only=False)
    with open(ZEINA_MLP_DIR / "scaler.pkl", "rb") as f:
        feat_scaler = pickle.load(f)
    with open(ZEINA_MLP_DIR / "target_scaler.pkl", "rb") as f:
        target_scaler = pickle.load(f)
    model = PersonalityMLP()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    X = feat_scaler.transform(features)
    with torch.no_grad():
        pred = model(torch.FloatTensor(X)).numpy()
    return target_scaler.inverse_transform(pred)


def evaluate(max_samples: int = 2000, seed: int = 42) -> dict:
    if not _zeina_ready():
        raise FileNotFoundError("Zeina MLP missing — run sync_zeina_models.py")

    X, _ = load_iam_features(max_samples)
    X_train, X_test = train_test_split(X, test_size=0.2, random_state=seed)

    cal_train = TraitCalibrator.fit(X_train)
    Y_train = labels_from_calibrator(X_train, cal_train)
    Y_test = labels_from_calibrator(X_test, cal_train)

    # Baseline 2: linear ridge on train split
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    ridge_preds = np.zeros_like(Y_test)
    for j in range(5):
        reg = Ridge(alpha=1.0)
        reg.fit(X_train_s, Y_train[:, j])
        ridge_preds[:, j] = reg.predict(X_test_s)

    Y_zeina = predict_zeina_mlp(X_test)
    Y_uncal = predict_uncalibrated(X_test)

    models = {
        "Zeina MLP (graphology)": Y_zeina,
        "Uncalibrated formula": Y_uncal,
        "Linear regression": ridge_preds,
    }

    summary = []
    trait_corr_rows = []
    for name, preds in models.items():
        flat_true = Y_test.ravel()
        flat_pred = preds.ravel()
        m = regression_metrics(flat_true, flat_pred)
        per = per_trait_pearson(Y_test, preds, DISPLAY_TRAITS)
        m["model"] = name
        m["mean_trait_pearson"] = float(np.mean(list(per.values())))
        summary.append({**m, **{f"pearson_{k}": v for k, v in per.items()}})
        for t, v in per.items():
            trait_corr_rows.append({"model": name, "trait": t, "pearson": v})

    df = pd.DataFrame(summary)
    trait_df = pd.DataFrame(trait_corr_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "personality_comparison.csv", index=False)
    trait_df.to_csv(RESULTS_DIR / "personality_per_trait.csv", index=False)
    with open(RESULTS_DIR / "personality_comparison.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    bar_compare(df, "mean_trait_pearson", "Module 3 — Mean trait Pearson vs rule labels", RESULTS_DIR / "mean_pearson_bar.png", "Pearson r")
    bar_compare(df, "mae", "Module 3 — Mean absolute error (traits)", RESULTS_DIR / "mae_bar.png", "MAE")

    # Per-trait grouped bar
    pivot = trait_df.pivot(index="trait", columns="model", values="pearson")
    fig_path = RESULTS_DIR / "per_trait_pearson.png"
    import matplotlib.pyplot as plt

    ax = pivot.plot(kind="bar", figsize=(9, 5), rot=0)
    ax.set_title("Module 3 — Pearson per graphology dimension", fontweight="bold")
    ax.set_ylabel("Pearson r")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()

    radar_trait_comparison(
        DISPLAY_TRAITS,
        {
            "Rule labels (mean)": Y_test.mean(axis=0).tolist(),
            "Zeina MLP (mean pred)": Y_zeina.mean(axis=0).tolist(),
        },
        "Mean trait profiles (test split)",
        RESULTS_DIR / "radar_mean_traits.png",
    )

    print(df[["model", "mean_trait_pearson", "pearson", "mae", "n"]].to_string(index=False))
    return {"summary": summary, "results_dir": str(RESULTS_DIR)}


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--max-samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    evaluate(args.max_samples, args.seed)
