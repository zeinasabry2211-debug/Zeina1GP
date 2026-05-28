"""Matplotlib figures for thesis evaluation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def bar_compare(df: pd.DataFrame, metric: str, title: str, path: Path, ylabel: str | None = None) -> None:
    """df columns: model, metric value."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#2d6a4f" if "Zeina" in m or "STS-B" in m or "Finetuned" in m else "#95a5a6" for m in df["model"]]
    ax.bar(df["model"], df[metric], color=colors, edgecolor="#1b4332", linewidth=0.6)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(ylabel or metric)
    ax.tick_params(axis="x", rotation=18)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, path)


def grouped_bar(
    df: pd.DataFrame,
    metrics: list[str],
    title: str,
    path: Path,
) -> None:
    """df: model + metric columns."""
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(df))
    w = 0.8 / len(metrics)
    for i, m in enumerate(metrics):
        offset = (i - len(metrics) / 2 + 0.5) * w
        ax.bar(x + offset, df[m], width=w, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=15, ha="right")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _save(fig, path)


def scatter_pred_true(y_true, y_pred, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, alpha=0.35, s=12, c="#40916c")
    lo = min(np.min(y_true), np.min(y_pred))
    hi = max(np.max(y_true), np.max(y_pred))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.6)
    ax.set_xlabel("Reference")
    ax.set_ylabel("Predicted")
    ax.set_title(title, fontweight="bold")
    ax.grid(alpha=0.3)
    _save(fig, path)


def _slug(name: str) -> str:
    return name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "-")


def plot_confusion_matrices_grid(
    trait_names: list[str],
    matrices: list[np.ndarray],
    model_name: str,
    path: Path,
) -> None:
    from sklearn.metrics import ConfusionMatrixDisplay

    n = len(trait_names)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
    axes = np.atleast_2d(axes).flatten()
    for i, (trait, cm) in enumerate(zip(trait_names, matrices)):
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Low", "High"])
        disp.plot(ax=axes[i], cmap="Blues", colorbar=False, values_format="d")
        axes[i].set_title(trait, fontsize=10)
    for j in range(len(trait_names), len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"Confusion matrices — {model_name} (median split)", fontweight="bold", y=1.02)
    _save(fig, path)


def plot_roc_curves_grid(
    trait_names: list[str],
    y_true: np.ndarray,
    y_pred_scores: np.ndarray,
    thresholds: np.ndarray,
    model_name: str,
    path: Path,
) -> None:
    from sklearn.metrics import RocCurveDisplay

    n = len(trait_names)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
    axes = np.atleast_2d(axes).flatten()
    for i, trait in enumerate(trait_names):
        yt = (y_true[:, i] >= thresholds[i]).astype(int)
        scores = y_pred_scores[:, i]
        ax = axes[i]
        if len(np.unique(yt)) < 2:
            ax.text(0.5, 0.5, "Single class", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(trait, fontsize=10)
            continue
        RocCurveDisplay.from_predictions(yt, scores, ax=ax)
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        ax.set_title(trait, fontsize=10)
    for j in range(len(trait_names), len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"ROC curves — {model_name} (median split)", fontweight="bold", y=1.02)
    _save(fig, path)


def models_comparison_grouped(
    df: pd.DataFrame,
    metrics: list[str],
    title: str,
    path: Path,
    *,
    ylabels: dict[str, str] | None = None,
    higher_is_better: dict[str, bool] | None = None,
) -> None:
    """Side-by-side bars per model for multiple metrics (thesis comparison figure)."""
    missing = [m for m in metrics if m not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for grouped chart: {missing}")
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 5))
    if len(metrics) == 1:
        axes = [axes]
    hib = higher_is_better or {}
    for ax, metric in zip(axes, metrics):
        sub = df.sort_values(metric, ascending=not hib.get(metric, True))
        colors = [
            "#2d6a4f" if any(x in str(m) for x in ("Zeina", "STS-B", "CatBoost"))
            else "#40916c" if "tuned" in str(m)
            else "#95a5a6"
            for m in sub["model"]
        ]
        ax.bar(range(len(sub)), sub[metric], color=colors, edgecolor="#1b4332", linewidth=0.5)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub["model"], rotation=22, ha="right", fontsize=8)
        ax.set_ylabel(ylabels.get(metric, metric) if ylabels else metric)
        ax.set_title(metric.replace("_", " ").title(), fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    _save(fig, path)


def radar_trait_comparison(
    trait_names: list[str],
    series: dict[str, list[float]],
    title: str,
    path: Path,
) -> None:
    labels = trait_names
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    for name, vals in series.items():
        v = vals + vals[:1]
        ax.plot(angles, v, "o-", linewidth=1.5, label=name, markersize=4)
        ax.fill(angles, v, alpha=0.08)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=9)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontweight="bold", pad=16)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=8)
    _save(fig, path)
