"""
Module 3 — Graphology personality evaluation on IAM-line images.

Ground truth: IAM-calibrated rule labels; calibrator fit on train split only (80%).
Models: Zeina MLP, LightGBM, XGBoost, CatBoost (tuned hyperparameters when available).

Metrics: Pearson / MAE (regression) + accuracy / ROC-AUC / confusion matrices (median-split classification)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import (  # noqa: E402
    binary_trait_classification_metrics,
    per_trait_pearson,
    regression_metrics,
    trait_median_thresholds,
)
from evaluation.plots import (  # noqa: E402
    _slug,
    bar_compare,
    plot_confusion_matrices_grid,
    plot_roc_curves_grid,
    radar_trait_comparison,
)
from evaluation.iam_features import IAM_TRAIN_SIZE, load_iam_features  # noqa: E402
from personality_boosting import (  # noqa: E402
    BOOSTING_DIR,
    HYPERPARAMS_PATH,
    fit_all_boosters,
    load_all_boosters,
    models_ready,
    predict_boosting,
    save_models,
)
from personality_mlp_train import mlp_ready, predict_mlp, train_mlp  # noqa: E402
from personality_tune import load_hyperparams, tune_boosters  # noqa: E402
from trait_rules import TRAIT_NAMES, TraitCalibrator, traits_from_features  # noqa: E402

RESULTS_DIR = ROOT / "evaluation" / "results" / "module3_personality"
CLASS_DIR = RESULTS_DIR / "classification"
DISPLAY_TRAITS = ["Variation", "Structure", "Energy", "Harmony", "Tension"]
TRAIT_LABELS = list(TRAIT_NAMES)

MODEL_DISPLAY = {
    "zeina_mlp": "Zeina MLP (graphology)",
    "lightgbm": "LightGBM (tuned)",
    "xgboost": "XGBoost (tuned)",
    "catboost": "CatBoost (tuned)",
}


def _evaluate_classification(
    models: dict[str, np.ndarray],
    y_test: np.ndarray,
    y_train: np.ndarray,
) -> list[dict]:
    """High vs low per trait (train median); save CSV, JSON, confusion + ROC plots."""
    CLASS_DIR.mkdir(parents=True, exist_ok=True)
    thresholds = trait_median_thresholds(y_train)
    all_rows: list[dict] = []

    for model_name, preds in models.items():
        trait_rows, matrices = binary_trait_classification_metrics(
            y_test, preds, thresholds, TRAIT_LABELS
        )
        slug = _slug(model_name)
        plot_confusion_matrices_grid(
            TRAIT_LABELS,
            matrices,
            model_name,
            CLASS_DIR / f"confusion_{slug}.png",
        )
        plot_roc_curves_grid(
            TRAIT_LABELS,
            y_test,
            preds,
            thresholds,
            model_name,
            CLASS_DIR / f"roc_{slug}.png",
        )
        for row in trait_rows:
            all_rows.append({"model": model_name, **row})

    clf_df = pd.DataFrame(all_rows)
    clf_df.to_csv(CLASS_DIR / "classification_per_trait.csv", index=False)

    summary_rows = []
    for model_name in models:
        sub = clf_df[clf_df["model"] == model_name]
        summary_rows.append(
            {
                "model": model_name,
                "accuracy_mean": float(sub["accuracy"].mean()),
                "roc_auc_mean": float(sub["roc_auc"].mean(skipna=True)),
                "f1_mean": float(sub["f1"].mean()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(CLASS_DIR / "classification_summary.csv", index=False)
    with open(CLASS_DIR / "classification_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)

    bar_compare(
        summary_df,
        "accuracy_mean",
        "Module 3 — Mean classification accuracy (median split)",
        CLASS_DIR / "accuracy_bar.png",
        "Accuracy",
    )
    bar_compare(
        summary_df,
        "roc_auc_mean",
        "Module 3 — Mean ROC-AUC (median split)",
        CLASS_DIR / "roc_auc_bar.png",
        "ROC-AUC",
    )

    print("\n  Classification (median split per trait):")
    print(summary_df.to_string(index=False))
    print(f"  Saved → {CLASS_DIR}/")
    return summary_rows


def labels_from_calibrator(features: np.ndarray, calibrator: TraitCalibrator) -> np.ndarray:
    out = []
    for i in range(len(features)):
        out.append(traits_from_features(features[i], calibrator=calibrator))
    return np.vstack(out)


def evaluate(
    max_samples: int = 2000,
    seed: int = 42,
    *,
    retrain_boosting: bool = False,
    retrain_mlp: bool = False,
    refresh_cache: bool = False,
    classification: bool = True,
    tune: bool = False,
    tune_trials: int = 24,
    tune_cv: int = 3,
) -> dict:
    X, _ = load_iam_features(max_samples, refresh_cache=refresh_cache)
    X_train, X_test = train_test_split(X, test_size=0.2, random_state=seed)

    cal_train = TraitCalibrator.fit(X_train)
    Y_train = labels_from_calibrator(X_train, cal_train)
    Y_test = labels_from_calibrator(X_test, cal_train)

    hp = load_hyperparams()
    if tune:
        print("  Hyperparameter search (train split only)…")
        hp = tune_boosters(
            X_train,
            Y_train,
            seed=seed,
            n_iter=tune_trials,
            cv=tune_cv,
            tune_mlp=True,
        )
        retrain_boosting = True
        retrain_mlp = True

    models: dict[str, np.ndarray] = {}

    if mlp_ready() and not retrain_mlp:
        print("  Loading Zeina MLP from models/zeina/mlp")
    else:
        print("  Training Zeina MLP…")
        train_mlp(X_train, Y_train, seed=seed, mlp_hp=hp.get("mlp"))
    models[MODEL_DISPLAY["zeina_mlp"]] = np.clip(predict_mlp(X_test), 0.0, 1.0)

    need_boost = retrain_boosting or not models_ready()
    if need_boost:
        if hp.get("tuned"):
            print("  Training boosters with tuned hyperparameters…")
        else:
            print("  Training boosters (default hyperparameters; use --tune to search)…")
        fitted = fit_all_boosters(X_train, Y_train, seed, hp=hp)
        save_models(
            fitted["lightgbm"],
            fitted["xgboost"],
            fitted["catboost"],
            cal_train,
            hp=hp,
        )
        print("  Saved models to", BOOSTING_DIR)
    else:
        print("  Loading saved boosters from", BOOSTING_DIR)
        if HYPERPARAMS_PATH.is_file():
            print(f"    hyperparams: {HYPERPARAMS_PATH.name} (tuned={hp.get('tuned', False)})")
        fitted = load_all_boosters()

    for key, label in (
        ("lightgbm", MODEL_DISPLAY["lightgbm"]),
        ("xgboost", MODEL_DISPLAY["xgboost"]),
        ("catboost", MODEL_DISPLAY["catboost"]),
    ):
        models[label] = predict_boosting(fitted[key], X_test)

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
    if HYPERPARAMS_PATH.is_file():
        import shutil

        shutil.copy(HYPERPARAMS_PATH, RESULTS_DIR / "hyperparams.json")

    bar_compare(
        df,
        "mean_trait_pearson",
        "Module 3 — Mean trait Pearson vs rule labels",
        RESULTS_DIR / "mean_pearson_bar.png",
        "Pearson r",
    )
    bar_compare(
        df, "mae", "Module 3 — Mean absolute error (traits)", RESULTS_DIR / "mae_bar.png", "MAE"
    )

    pivot = trait_df.pivot(index="trait", columns="model", values="pearson")
    fig_path = RESULTS_DIR / "per_trait_pearson.png"
    import matplotlib.pyplot as plt

    ax = pivot.plot(kind="bar", figsize=(11, 5), rot=0)
    ax.set_title("Module 3 — Pearson per graphology dimension", fontweight="bold")
    ax.set_ylabel("Pearson r")
    ax.legend(fontsize=6, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()

    radar_series = {"Rule labels (mean)": Y_test.mean(axis=0).tolist()}
    for label, preds in models.items():
        short = label.split("(")[0].strip()
        radar_series[f"{short} (mean pred)"] = preds.mean(axis=0).tolist()
    radar_trait_comparison(
        DISPLAY_TRAITS,
        radar_series,
        "Mean trait profiles (test split)",
        RESULTS_DIR / "radar_mean_traits.png",
    )

    print("\n  Regression:")
    print(df[["model", "mean_trait_pearson", "pearson", "mae", "n"]].to_string(index=False))

    clf_summary = []
    if classification:
        clf_summary = _evaluate_classification(models, Y_test, Y_train)

    from evaluation.plot_results import plot_module3  # noqa: E402

    print("\n  Saving comparison figures…")
    plot_module3(RESULTS_DIR)

    return {
        "summary": summary,
        "classification": clf_summary,
        "results_dir": str(RESULTS_DIR),
        "classification_dir": str(CLASS_DIR),
        "hyperparams": hp,
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--max-samples",
        type=int,
        default=2000,
        help="Max IAM lines (0 = full train split, ~6482)",
    )
    p.add_argument("--full", action="store_true", help="Use entire IAM-line train split")
    p.add_argument("--refresh-cache", action="store_true", help="Re-extract features (ignore cache)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--retrain-boosting",
        action="store_true",
        help="Retrain LightGBM/XGBoost/CatBoost even if saved",
    )
    p.add_argument("--retrain-mlp", action="store_true", help="Retrain MLP even if saved")
    p.add_argument(
        "--tune",
        action="store_true",
        help="Run RandomizedSearchCV + MLP grid, then retrain all models",
    )
    p.add_argument(
        "--tune-trials",
        type=int,
        default=24,
        help="Random search iterations per booster (with --tune)",
    )
    p.add_argument(
        "--tune-cv",
        type=int,
        default=3,
        help="CV folds for booster tuning (with --tune)",
    )
    p.add_argument(
        "--no-classification",
        action="store_true",
        help="Skip accuracy / ROC / confusion matrix outputs",
    )
    args = p.parse_args()
    max_samples = 0 if args.full else args.max_samples
    if args.full:
        print(f"  Full IAM-line train split (~{IAM_TRAIN_SIZE} lines)")
    evaluate(
        max_samples,
        args.seed,
        retrain_boosting=args.retrain_boosting,
        retrain_mlp=args.retrain_mlp,
        refresh_cache=args.refresh_cache,
        classification=not args.no_classification,
        tune=args.tune,
        tune_trials=args.tune_trials,
        tune_cv=args.tune_cv,
    )
