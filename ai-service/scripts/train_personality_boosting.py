#!/usr/bin/env python3
"""
Train Module 3 models: LightGBM, XGBoost, CatBoost (+ optional hyperparameter search) and Zeina MLP.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.eval_module3_personality import labels_from_calibrator  # noqa: E402
from evaluation.iam_features import IAM_TRAIN_SIZE, load_iam_features  # noqa: E402
from evaluation.metrics import regression_metrics  # noqa: E402
from personality_boosting import (  # noqa: E402
    BOOSTING_DIR,
    fit_all_boosters,
    predict_boosting,
    save_models,
)
from personality_tune import load_hyperparams, tune_boosters  # noqa: E402
from trait_rules import TraitCalibrator  # noqa: E402

META_PATH = BOOSTING_DIR / "train_meta.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Module 3 personality models")
    parser.add_argument("--max-samples", type=int, default=2000, help="0 = full train split")
    parser.add_argument("--full", action="store_true", help=f"All IAM train lines (~{IAM_TRAIN_SIZE})")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--tune", action="store_true", help="RandomizedSearchCV before final fit")
    parser.add_argument("--tune-trials", type=int, default=24)
    parser.add_argument("--tune-cv", type=int, default=3)
    parser.add_argument("--skip-mlp", action="store_true")
    args = parser.parse_args()

    max_samples = 0 if args.full else args.max_samples
    label = f"full train (~{IAM_TRAIN_SIZE})" if max_samples <= 0 else str(max_samples)
    print(f"Loading IAM-line features: {label}")
    X, _ = load_iam_features(max_samples, refresh_cache=args.refresh_cache)
    print(f"  features shape: {X.shape}")

    X_train, X_test = train_test_split(X, test_size=args.test_size, random_state=args.seed)
    calibrator = TraitCalibrator.fit(X_train)
    Y_train = labels_from_calibrator(X_train, calibrator)
    Y_test = labels_from_calibrator(X_test, calibrator)
    print(f"  train: {len(X_train)}, test: {len(X_test)}")

    hp = load_hyperparams()
    if args.tune:
        hp = tune_boosters(
            X_train,
            Y_train,
            seed=args.seed,
            n_iter=args.tune_trials,
            cv=args.tune_cv,
            tune_mlp=not args.skip_mlp,
        )

    print("Training LightGBM, XGBoost, CatBoost…")
    fitted = fit_all_boosters(X_train, Y_train, args.seed, hp=hp)
    save_models(
        fitted["lightgbm"],
        fitted["xgboost"],
        fitted["catboost"],
        calibrator,
        hp=hp,
    )

    for name, key in [
        ("LightGBM", "lightgbm"),
        ("XGBoost", "xgboost"),
        ("CatBoost", "catboost"),
    ]:
        preds = predict_boosting(fitted[key], X_test)
        m = regression_metrics(Y_test.ravel(), preds.ravel())
        print(f"  {name} test — Pearson {m['pearson']:.4f}, MAE {m['mae']:.4f}")

    if not args.skip_mlp:
        from personality_mlp_train import train_mlp  # noqa: E402

        print("Training Zeina MLP (same train split)…")
        train_mlp(X_train, Y_train, seed=args.seed, mlp_hp=hp.get("mlp"))

    meta = {
        "max_samples": max_samples,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "seed": args.seed,
        "feature_dim": int(X.shape[1]),
        "n_traits": int(Y_train.shape[1]),
        "tuned": bool(hp.get("tuned")),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved models under {BOOSTING_DIR}")


if __name__ == "__main__":
    main()
