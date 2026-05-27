#!/usr/bin/env python3
"""
Train personality MLP on features extracted from synthetic handwriting images
(same extractor used at inference — aligned distribution).
"""

from __future__ import annotations

import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graphology import extract_features, synthesize_handwriting_image  # noqa: E402
from personality import PersonalityMLP, TARGET_COLUMNS  # noqa: E402

MODELS_DIR = ROOT / "models"
MLP_PATH = MODELS_DIR / "mlp_best.pt"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
TARGET_SCALER_PATH = MODELS_DIR / "target_scaler.pkl"

TRAIT_KEYS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_dataset(n_samples: int = 2000, tmp_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    tmp = tmp_dir or (ROOT / "data" / "synthetic_images")
    tmp.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    W = rng.standard_normal((16, 5)).astype(np.float32) * 0.35

    X_list, y_list = [], []
    for i in range(n_samples):
        img = synthesize_handwriting_image(i)
        img_path = tmp / f"sample_{i:05d}.png"
        img.save(img_path)
        feat = extract_features(img_path)
        logits = feat @ W + rng.standard_normal(5).astype(np.float32) * 0.25
        traits = 1.0 / (1.0 + np.exp(-logits))
        X_list.append(feat)
        y_list.append(traits)

    return np.vstack(X_list), np.vstack(y_list)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=25)
    args = parser.parse_args()

    print("Building synthetic dataset from handwriting images...")
    set_seed(42)
    X, y = build_dataset(args.samples)

    X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.1 / 0.8, random_state=42
    )

    feature_scaler = StandardScaler()
    X_train_s = feature_scaler.fit_transform(X_train)
    X_val_s = feature_scaler.transform(X_val)

    target_scaler = MinMaxScaler(feature_range=(0, 1))
    y_train_s = target_scaler.fit_transform(y_train)
    y_val_s = target_scaler.transform(y_val)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PersonalityMLP().to(device)
    loss_fn = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)

    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train_s), torch.FloatTensor(y_train_s)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val_s), torch.FloatTensor(y_val_s)),
        batch_size=args.batch_size,
    )

    best_mae = float("inf")
    best_state = None
    patience = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                preds.append(model(xb.to(device)).cpu().numpy())
                targets.append(yb.numpy())
        preds = np.vstack(preds)
        targets = np.vstack(targets)
        val_mae = float(np.mean(np.abs(preds - targets)))
        scheduler.step(val_mae)

        if val_mae < best_mae:
            best_mae = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}  val_mae={val_mae:.5f}  best={best_mae:.5f}")

        if patience >= args.patience:
            print(f"Early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": best_state, "target_columns": TARGET_COLUMNS, "best_val_mae": best_mae},
        MLP_PATH,
    )
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(feature_scaler, f)
    with open(TARGET_SCALER_PATH, "wb") as f:
        pickle.dump(target_scaler, f)

    print(f"Saved MLP to {MLP_PATH} (val MAE scaled={best_mae:.5f})")


if __name__ == "__main__":
    main()
