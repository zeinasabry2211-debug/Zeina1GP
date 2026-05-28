"""
Train/save/load LightGBM, XGBoost, and CatBoost for Module 3 (no PyTorch import).
Hyperparameters loaded from models/zeina/personality_boosting/hyperparams.json when present.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.multioutput import MultiOutputRegressor

from personality_tune import DEFAULT_HYPERPARAMS, HYPERPARAMS_PATH, load_hyperparams

BOOSTING_DIR = Path(__file__).resolve().parent / "models" / "zeina" / "personality_boosting"
LGBM_PATH = BOOSTING_DIR / "lightgbm.pkl"
XGB_DIR = BOOSTING_DIR / "xgb_models"
CATBOOST_DIR = BOOSTING_DIR / "catboost_models"
CALIBRATOR_PATH = BOOSTING_DIR / "trait_calibrator.pkl"
N_TRAITS = 5

BOOSTER_NAMES = ("lightgbm", "xgboost", "catboost")


def _hp(name: str, params: dict[str, Any] | None) -> dict[str, Any]:
    if params is not None and name in params:
        return dict(params[name])
    return dict(load_hyperparams()[name])


def fit_lightgbm(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    seed: int,
    *,
    hp: dict[str, Any] | None = None,
) -> MultiOutputRegressor:
    from lightgbm import LGBMRegressor

    cfg = _hp("lightgbm", hp)
    base = LGBMRegressor(
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
        **cfg,
    )
    model = MultiOutputRegressor(base)
    model.fit(X_train, Y_train)
    return model


def fit_xgboost(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    seed: int,
    *,
    hp: dict[str, Any] | None = None,
) -> MultiOutputRegressor:
    from xgboost import XGBRegressor

    cfg = _hp("xgboost", hp)
    base = XGBRegressor(
        objective="reg:squarederror",
        random_state=seed,
        n_jobs=-1,
        **cfg,
    )
    model = MultiOutputRegressor(base)
    model.fit(X_train, Y_train)
    return model


def fit_catboost(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    seed: int,
    *,
    hp: dict[str, Any] | None = None,
) -> MultiOutputRegressor:
    from catboost import CatBoostRegressor

    cfg = _hp("catboost", hp)
    base = CatBoostRegressor(
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
        **cfg,
    )
    model = MultiOutputRegressor(base)
    model.fit(X_train, Y_train)
    return model


def fit_all_boosters(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    seed: int,
    *,
    hp: dict[str, Any] | None = None,
) -> dict[str, MultiOutputRegressor]:
    hp = hp or load_hyperparams()
    return {
        "lightgbm": fit_lightgbm(X_train, Y_train, seed, hp=hp),
        "xgboost": fit_xgboost(X_train, Y_train, seed, hp=hp),
        "catboost": fit_catboost(X_train, Y_train, seed, hp=hp),
    }


def predict_boosting(model: MultiOutputRegressor, X: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(model.predict(X), dtype=float), 0.0, 1.0)


def save_models(
    lgbm: MultiOutputRegressor,
    xgb: MultiOutputRegressor,
    catboost: MultiOutputRegressor,
    calibrator,
    *,
    hp: dict[str, Any] | None = None,
) -> None:
    BOOSTING_DIR.mkdir(parents=True, exist_ok=True)
    with open(LGBM_PATH, "wb") as f:
        pickle.dump(lgbm, f)

    XGB_DIR.mkdir(parents=True, exist_ok=True)
    for i, est in enumerate(xgb.estimators_):
        est.save_model(str(XGB_DIR / f"trait_{i}.json"))

    CATBOOST_DIR.mkdir(parents=True, exist_ok=True)
    for i, est in enumerate(catboost.estimators_):
        est.save_model(str(CATBOOST_DIR / f"trait_{i}.cbm"))

    with open(CALIBRATOR_PATH, "wb") as f:
        pickle.dump(calibrator, f)

    if hp is not None:
        with open(HYPERPARAMS_PATH, "w", encoding="utf-8") as f:
            json.dump(hp, f, indent=2)
    elif not HYPERPARAMS_PATH.is_file():
        defaults = dict(DEFAULT_HYPERPARAMS)
        defaults["tuned"] = False
        with open(HYPERPARAMS_PATH, "w", encoding="utf-8") as f:
            json.dump(defaults, f, indent=2)


def load_lightgbm() -> MultiOutputRegressor:
    with open(LGBM_PATH, "rb") as f:
        return pickle.load(f)


def load_xgboost() -> MultiOutputRegressor:
    from xgboost import XGBRegressor

    estimators = []
    for i in range(N_TRAITS):
        m = XGBRegressor()
        m.load_model(str(XGB_DIR / f"trait_{i}.json"))
        estimators.append(m)
    wrapper = MultiOutputRegressor(XGBRegressor())
    wrapper.estimators_ = estimators
    return wrapper


def load_catboost() -> MultiOutputRegressor:
    from catboost import CatBoostRegressor

    estimators = []
    for i in range(N_TRAITS):
        m = CatBoostRegressor()
        m.load_model(str(CATBOOST_DIR / f"trait_{i}.cbm"))
        estimators.append(m)
    wrapper = MultiOutputRegressor(CatBoostRegressor())
    wrapper.estimators_ = estimators
    return wrapper


def load_all_boosters() -> dict[str, MultiOutputRegressor]:
    return {
        "lightgbm": load_lightgbm(),
        "xgboost": load_xgboost(),
        "catboost": load_catboost(),
    }


def models_ready() -> bool:
    if not LGBM_PATH.is_file() or not CALIBRATOR_PATH.is_file():
        return False
    if not all((XGB_DIR / f"trait_{i}.json").is_file() for i in range(N_TRAITS)):
        return False
    return all((CATBOOST_DIR / f"trait_{i}.cbm").is_file() for i in range(N_TRAITS))
