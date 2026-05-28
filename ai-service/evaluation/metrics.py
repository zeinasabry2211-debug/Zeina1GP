"""Shared metric helpers for thesis evaluation."""

from __future__ import annotations

import re

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def edit_distance(a: str, b: str) -> int:
    a, b = normalize_text(a), normalize_text(b)
    if a == b:
        return 0
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
    return dp[m]


def cer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    n, m = len(ref_words), len(hyp_words)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
    return dp[m] / n


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) < 2:
        return {"pearson": float("nan"), "spearman": float("nan"), "mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "n": len(y_true)}
    p, _ = pearsonr(y_true, y_pred)
    s, _ = spearmanr(y_true, y_pred)
    return {
        "pearson": float(p),
        "spearman": float(s),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }


def per_trait_pearson(y_true: np.ndarray, y_pred: np.ndarray, names: list[str]) -> dict[str, float]:
    out = {}
    for i, name in enumerate(names):
        p, _ = pearsonr(y_true[:, i], y_pred[:, i])
        out[name] = float(p)
    return out


def trait_median_thresholds(y_train: np.ndarray) -> np.ndarray:
    """Per-trait median on train split → high (1) vs low (0) on test."""
    return np.median(y_train, axis=0)


def binary_trait_classification_metrics(
    y_true: np.ndarray,
    y_pred_scores: np.ndarray,
    thresholds: np.ndarray,
    trait_names: list[str],
) -> tuple[list[dict], list[np.ndarray]]:
    """
    Binarize continuous traits at train medians; score predictions with continuous values for ROC.
    Returns per-trait metric dicts and confusion matrices (2x2).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred_scores = np.asarray(y_pred_scores, dtype=float)
    rows: list[dict] = []
    matrices: list[np.ndarray] = []

    for i, name in enumerate(trait_names):
        yt = (y_true[:, i] >= thresholds[i]).astype(int)
        yp_bin = (y_pred_scores[:, i] >= thresholds[i]).astype(int)
        scores = y_pred_scores[:, i]
        cm = confusion_matrix(yt, yp_bin, labels=[0, 1])

        row: dict = {
            "trait": name,
            "accuracy": float(accuracy_score(yt, yp_bin)),
            "precision": float(precision_score(yt, yp_bin, zero_division=0)),
            "recall": float(recall_score(yt, yp_bin, zero_division=0)),
            "f1": float(f1_score(yt, yp_bin, zero_division=0)),
            "n_high": int(yt.sum()),
            "n_low": int(len(yt) - yt.sum()),
        }
        if len(np.unique(yt)) < 2:
            row["roc_auc"] = float("nan")
        else:
            try:
                row["roc_auc"] = float(roc_auc_score(yt, scores))
            except ValueError:
                row["roc_auc"] = float("nan")

        rows.append(row)
        matrices.append(cm)

    return rows, matrices
