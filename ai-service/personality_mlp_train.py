"""
Train Zeina PersonalityMLP on tabular IAM features + calibrated labels (same setup as boosting baselines).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from config import ZEINA_MLP_DIR
from personality import PersonalityMLP, TRAIT_KEYS

TARGET_COLUMNS = TRAIT_KEYS


def mlp_ready(model_dir: Path | None = None) -> bool:
    d = model_dir or ZEINA_MLP_DIR
    return (
        (d / "mlp_best.pt").is_file()
        and (d / "scaler.pkl").is_file()
        and (d / "target_scaler.pkl").is_file()
    )


def train_mlp(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    *,
    seed: int = 42,
    epochs: int = 120,
    batch_size: int | None = None,
    patience: int = 25,
    out_dir: Path | None = None,
    mlp_hp: dict | None = None,
) -> PersonalityMLP:
    """Train MLP on feature matrix and trait labels; save to models/zeina/mlp/."""
    if mlp_hp is None:
        try:
            from personality_tune import load_hyperparams

            mlp_hp = load_hyperparams().get("mlp", {})
        except Exception:
            mlp_hp = {}
    lr = float(mlp_hp.get("lr", 5e-4))
    weight_decay = float(mlp_hp.get("weight_decay", 1e-4))
    batch_size = int(batch_size or mlp_hp.get("batch_size", 32))
    dropout1 = float(mlp_hp.get("dropout1", 0.25))
    dropout2 = float(mlp_hp.get("dropout2", 0.15))

    out = out_dir or ZEINA_MLP_DIR
    out.mkdir(parents=True, exist_ok=True)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, Y_train, test_size=0.1, random_state=seed
    )

    feature_scaler = StandardScaler()
    X_tr_s = feature_scaler.fit_transform(X_tr)
    X_val_s = feature_scaler.transform(X_val)

    target_scaler = MinMaxScaler(feature_range=(0, 1))
    y_tr_s = target_scaler.fit_transform(y_tr)
    y_val_s = target_scaler.transform(y_val)

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PersonalityMLP(dropout1=dropout1, dropout2=dropout2).to(device)
    loss_fn = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_tr_s), torch.FloatTensor(y_tr_s)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val_s), torch.FloatTensor(y_val_s)),
        batch_size=batch_size,
    )

    best_mae = float("inf")
    best_state = None
    wait = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss_fn(model(xb), yb).backward()
            optimizer.step()

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                preds.append(model(xb.to(device)).cpu().numpy())
                targets.append(yb.numpy())
        val_mae = float(np.mean(np.abs(np.vstack(preds) - np.vstack(targets))))
        scheduler.step(val_mae)

        if val_mae < best_mae:
            best_mae = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    torch.save(
        {
            "model_state_dict": best_state,
            "target_columns": TARGET_COLUMNS,
            "best_val_mae": best_mae,
        },
        out / "mlp_best.pt",
    )
    with open(out / "scaler.pkl", "wb") as f:
        pickle.dump(feature_scaler, f)
    with open(out / "target_scaler.pkl", "wb") as f:
        pickle.dump(target_scaler, f)

    return model


def predict_mlp(features: np.ndarray, model_dir: Path | None = None) -> np.ndarray:
    out = model_dir or ZEINA_MLP_DIR
    ckpt = torch.load(out / "mlp_best.pt", map_location="cpu", weights_only=False)
    with open(out / "scaler.pkl", "rb") as f:
        feat_scaler = pickle.load(f)
    with open(out / "target_scaler.pkl", "rb") as f:
        target_scaler = pickle.load(f)
    model = PersonalityMLP()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    X = feat_scaler.transform(features)
    with torch.no_grad():
        pred = model(torch.FloatTensor(X)).numpy()
    return target_scaler.inverse_transform(pred)
