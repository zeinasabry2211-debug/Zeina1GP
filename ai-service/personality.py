"""
Module 3 — Big Five traits from handwriting (zeina Kaggle MLP or local image-aligned MLP).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from config import LOCAL_MLP_DIR, PERSONALITY_MODE, ZEINA_MLP_DIR
from graphology import extract_features
from trait_rules import load_calibrator, traits_from_features

TRAIT_KEYS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]


class PersonalityMLP(nn.Module):
    def __init__(self, dropout1: float = 0.25, dropout2: float = 0.15):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout1),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 5),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _zeina_ready() -> bool:
    d = ZEINA_MLP_DIR
    return (d / "mlp_best.pt").exists() and (d / "scaler.pkl").exists() and (d / "target_scaler.pkl").exists()


def _local_ready() -> bool:
    d = LOCAL_MLP_DIR
    return (d / "mlp_best.pt").exists() and (d / "scaler.pkl").exists() and (d / "target_scaler.pkl").exists()


def _resolve_mode() -> str:
    mode = PERSONALITY_MODE
    if mode == "zeina":
        return "zeina" if _zeina_ready() else "heuristic"
    if mode == "local":
        return "local" if _local_ready() else "heuristic"
    # auto: prefer zeina (your GP training), else local synthetic MLP
    if _zeina_ready():
        return "zeina"
    if _local_ready():
        return "local"
    return "heuristic"


def _load_mlp_bundle(model_dir: Path):
    ckpt = torch.load(model_dir / "mlp_best.pt", map_location="cpu", weights_only=False)
    with open(model_dir / "scaler.pkl", "rb") as f:
        feature_scaler = pickle.load(f)
    with open(model_dir / "target_scaler.pkl", "rb") as f:
        target_scaler = pickle.load(f)
    model = PersonalityMLP()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, feature_scaler, target_scaler


def get_personality_info() -> dict:
    active = _resolve_mode()
    return {
        "mode": PERSONALITY_MODE,
        "active": active,
        "zeina_ready": _zeina_ready(),
        "local_ready": _local_ready(),
        "zeina_dir": str(ZEINA_MLP_DIR),
    }


def predict_traits_from_image(image_path: str | Path) -> dict[str, float]:
    mode = _resolve_mode()
    features = extract_features(image_path).reshape(1, -1)

    if mode == "heuristic":
        return _heuristic_traits(features[0])

    model_dir = ZEINA_MLP_DIR if mode == "zeina" else LOCAL_MLP_DIR
    model, feature_scaler, target_scaler = _load_mlp_bundle(model_dir)

    scaled = feature_scaler.transform(features)
    with torch.no_grad():
        preds_scaled = model(torch.FloatTensor(scaled)).numpy()
    preds = target_scaler.inverse_transform(preds_scaled)[0]
    preds = np.clip(preds, 0.0, 1.0)

    return {key: float(preds[i]) for i, key in enumerate(TRAIT_KEYS)}


def _heuristic_traits(features: np.ndarray) -> dict[str, float]:
    cal = load_calibrator()
    traits = traits_from_features(features, calibrator=cal)
    return {key: float(traits[i]) for i, key in enumerate(TRAIT_KEYS)}
