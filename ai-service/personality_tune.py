"""
Hyperparameter search for Module 3 tabular models (LightGBM, XGBoost, CatBoost, MLP).
Uses RandomizedSearchCV on the train split only (no test leakage).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import RandomizedSearchCV, train_test_split

ROOT = Path(__file__).resolve().parent
BOOSTING_DIR = ROOT / "models" / "zeina" / "personality_boosting"
HYPERPARAMS_PATH = BOOSTING_DIR / "hyperparams.json"

DEFAULT_HYPERPARAMS: dict[str, Any] = {
    "lightgbm": {
        "n_estimators": 800,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 20,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
    },
    "xgboost": {
        "n_estimators": 900,
        "learning_rate": 0.05,
        "max_depth": 6,
        "min_child_weight": 3,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
    },
    "catboost": {
        "iterations": 900,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        "subsample": 0.9,
    },
    "mlp": {
        "lr": 5e-4,
        "weight_decay": 1e-4,
        "batch_size": 32,
        "dropout1": 0.25,
        "dropout2": 0.15,
    },
    "tuned": False,
}


def load_hyperparams() -> dict[str, Any]:
    if HYPERPARAMS_PATH.is_file():
        with open(HYPERPARAMS_PATH, encoding="utf-8") as f:
            data = json.load(f)
        merged = {**DEFAULT_HYPERPARAMS, **data}
        for key in ("lightgbm", "xgboost", "catboost", "mlp"):
            merged[key] = {**DEFAULT_HYPERPARAMS[key], **data.get(key, {})}
        return merged
    return dict(DEFAULT_HYPERPARAMS)


def save_hyperparams(params: dict[str, Any]) -> None:
    BOOSTING_DIR.mkdir(parents=True, exist_ok=True)
    with open(HYPERPARAMS_PATH, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)


def _lgbm_estimator(seed: int):
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )


def _xgb_estimator(seed: int):
    from xgboost import XGBRegressor

    return XGBRegressor(
        objective="reg:squarederror",
        random_state=seed,
        n_jobs=-1,
    )


def _catboost_estimator(seed: int):
    from catboost import CatBoostRegressor

    return CatBoostRegressor(
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )


LGBM_SEARCH = {
    "estimator__n_estimators": [400, 600, 800, 1000, 1200],
    "estimator__learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
    "estimator__num_leaves": [31, 63, 95, 127],
    "estimator__min_child_samples": [5, 10, 20, 40],
    "estimator__subsample": [0.7, 0.85, 0.95, 1.0],
    "estimator__colsample_bytree": [0.7, 0.85, 0.95, 1.0],
    "estimator__reg_lambda": [0.1, 0.5, 1.0, 3.0, 5.0],
}

XGB_SEARCH = {
    "estimator__n_estimators": [400, 600, 800, 1000],
    "estimator__learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
    "estimator__max_depth": [4, 5, 6, 7, 8],
    "estimator__min_child_weight": [1, 3, 5, 7],
    "estimator__subsample": [0.7, 0.85, 0.95, 1.0],
    "estimator__colsample_bytree": [0.7, 0.85, 0.95, 1.0],
    "estimator__reg_lambda": [0.1, 0.5, 1.0, 3.0, 5.0],
}

CATBOOST_SEARCH = {
    "estimator__iterations": [400, 600, 800, 1000, 1200],
    "estimator__learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
    "estimator__depth": [4, 5, 6, 7, 8],
    "estimator__l2_leaf_reg": [1.0, 3.0, 5.0, 10.0],
    "estimator__subsample": [0.7, 0.85, 0.95, 1.0],
}


def _random_search(
    name: str,
    estimator,
    param_grid: dict,
    X: np.ndarray,
    Y: np.ndarray,
    *,
    seed: int,
    n_iter: int,
    cv: int,
) -> dict[str, Any]:
    """
    Tune on mean trait score (single regressor) for speed, then apply params to
    MultiOutputRegressor for all five traits — same hyperparams per trait.
    """
    grid = {k.replace("estimator__", ""): v for k, v in param_grid.items()}
    y_proxy = Y.mean(axis=1)
    search = RandomizedSearchCV(
        estimator,
        param_distributions=grid,
        n_iter=n_iter,
        scoring="neg_mean_absolute_error",
        cv=cv,
        random_state=seed,
        n_jobs=-1,
        refit=True,
        verbose=1,
    )
    print(f"  Tuning {name} ({n_iter} trials, {cv}-fold CV, proxy=mean trait)…")
    search.fit(X, y_proxy)
    best = dict(search.best_params_)
    mae = -float(search.best_score_)
    print(f"    {name} best CV MAE={mae:.5f} params={best}")
    return best


def tune_boosters(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    *,
    seed: int = 42,
    n_iter: int = 24,
    cv: int = 3,
    tune_mlp: bool = True,
) -> dict[str, Any]:
    """Search hyperparameters on train data; write hyperparams.json."""
    params = load_hyperparams()
    params["seed"] = seed
    params["tune_n_iter"] = n_iter
    params["tune_cv"] = cv

    params["lightgbm"] = _random_search(
        "LightGBM",
        _lgbm_estimator(seed),
        LGBM_SEARCH,
        X_train,
        Y_train,
        seed=seed,
        n_iter=n_iter,
        cv=cv,
    )
    params["xgboost"] = _random_search(
        "XGBoost",
        _xgb_estimator(seed),
        XGB_SEARCH,
        X_train,
        Y_train,
        seed=seed,
        n_iter=n_iter,
        cv=cv,
    )
    params["catboost"] = _random_search(
        "CatBoost",
        _catboost_estimator(seed),
        CATBOOST_SEARCH,
        X_train,
        Y_train,
        seed=seed,
        n_iter=n_iter,
        cv=cv,
    )

    if tune_mlp:
        params["mlp"] = tune_mlp_hyperparams(X_train, Y_train, seed=seed)

    params["tuned"] = True
    save_hyperparams(params)
    print(f"  Saved hyperparameters → {HYPERPARAMS_PATH}")
    return params


def tune_mlp_hyperparams(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Small grid over MLP lr / dropout / batch (fast inner val split)."""
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import MinMaxScaler, StandardScaler
    from torch.utils.data import DataLoader, TensorDataset

    from personality import PersonalityMLP

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, Y_train, test_size=0.15, random_state=seed
    )
    feat_scaler = StandardScaler()
    X_tr_s = feat_scaler.fit_transform(X_tr)
    X_val_s = feat_scaler.transform(X_val)
    tgt_scaler = MinMaxScaler(feature_range=(0, 1))
    y_tr_s = tgt_scaler.fit_transform(y_tr)
    y_val_s = tgt_scaler.transform(y_val)

    candidates = [
        {"lr": 3e-4, "weight_decay": 1e-4, "batch_size": 32, "dropout1": 0.25, "dropout2": 0.15},
        {"lr": 5e-4, "weight_decay": 1e-4, "batch_size": 32, "dropout1": 0.25, "dropout2": 0.15},
        {"lr": 8e-4, "weight_decay": 1e-4, "batch_size": 32, "dropout1": 0.2, "dropout2": 0.1},
        {"lr": 5e-4, "weight_decay": 5e-5, "batch_size": 64, "dropout1": 0.3, "dropout2": 0.15},
        {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "dropout1": 0.25, "dropout2": 0.1},
        {"lr": 5e-4, "weight_decay": 1e-3, "batch_size": 48, "dropout1": 0.15, "dropout2": 0.1},
    ]

    best_mae = float("inf")
    best_cfg = candidates[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"  Tuning MLP ({len(candidates)} configs)…")
    for cfg in candidates:
        torch.manual_seed(seed)
        model = PersonalityMLP(dropout1=cfg["dropout1"], dropout2=cfg["dropout2"]).to(device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
        loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_tr_s), torch.FloatTensor(y_tr_s)),
            batch_size=cfg["batch_size"],
            shuffle=True,
        )
        loss_fn = nn.SmoothL1Loss()
        for _ in range(80):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss_fn(model(xb), yb).backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            pred_s = model(torch.FloatTensor(X_val_s).to(device)).cpu().numpy()
        pred = tgt_scaler.inverse_transform(pred_s)
        mae = float(np.mean(np.abs(pred - y_val)))
        if mae < best_mae:
            best_mae = mae
            best_cfg = cfg

    print(f"    MLP best val MAE={best_mae:.5f} params={best_cfg}")
    return best_cfg
