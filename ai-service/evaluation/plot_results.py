"""
Regenerate thesis figures from saved CSV/JSON (no retraining).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.plots import (  # noqa: E402
    bar_compare,
    grouped_bar,
    models_comparison_grouped,
    radar_trait_comparison,
    scatter_pred_true,
)

M2_DIR = ROOT / "evaluation" / "results" / "module2_semantic"
M3_DIR = ROOT / "evaluation" / "results" / "module3_personality"
M3_CLF = M3_DIR / "classification"


def plot_module2(results_dir: Path | None = None) -> list[Path]:
    out = results_dir or M2_DIR
    csv_path = out / "semantic_comparison.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Run eval_module2_semantic.py first: {csv_path}")
    df = pd.read_csv(csv_path)
    saved: list[Path] = []

    for metric in ("pearson", "spearman", "mae"):
        p = out / f"{metric}_bar.png"
        bar_compare(
            df,
            metric,
            f"Module 2 — {metric.upper()} (STS-B validation)",
            p,
            metric.upper(),
        )
        saved.append(p)

    p = out / "models_comparison_grouped.png"
    models_comparison_grouped(
        df,
        ["pearson", "spearman", "mae"],
        "Module 2 — Model comparison (STS-B validation)",
        p,
        ylabels={"pearson": "Pearson r", "spearman": "Spearman ρ", "mae": "MAE"},
        higher_is_better={"pearson": True, "spearman": True, "mae": False},
    )
    saved.append(p)

    p = out / "metrics_grouped_bar.png"
    grouped_bar(df, ["pearson", "spearman", "mae"], "Module 2 — All metrics by model", p)
    saved.append(p)

    print(f"  Module 2 plots → {out} ({len(saved)} bar charts)")
    return saved


def plot_module3(results_dir: Path | None = None) -> list[Path]:
    out = results_dir or M3_DIR
    reg_csv = out / "personality_comparison.csv"
    trait_csv = out / "personality_per_trait.csv"
    clf_csv = M3_CLF / "classification_summary.csv"
    if not reg_csv.is_file():
        raise FileNotFoundError(f"Run eval_module3_personality.py first: {reg_csv}")

    df = pd.read_csv(reg_csv)
    saved: list[Path] = []

    for metric, ylabel in (
        ("mean_trait_pearson", "Mean trait Pearson r"),
        ("pearson", "Overall Pearson r"),
        ("mae", "MAE"),
        ("spearman", "Spearman ρ"),
        ("r2", "R²"),
    ):
        if metric not in df.columns:
            continue
        p = out / f"{metric}_bar.png"
        bar_compare(
            df,
            metric,
            f"Module 3 — {ylabel} vs rule labels",
            p,
            ylabel,
        )
        saved.append(p)

    p = out / "models_comparison_regression.png"
    models_comparison_grouped(
        df,
        ["pearson", "mean_trait_pearson", "mae"],
        "Module 3 — Regression comparison (all models)",
        p,
        ylabels={
            "pearson": "Pearson r",
            "mean_trait_pearson": "Mean trait r",
            "mae": "MAE",
        },
        higher_is_better={"pearson": True, "mean_trait_pearson": True, "mae": False},
    )
    saved.append(p)

    if trait_csv.is_file():
        trait_df = pd.read_csv(trait_csv)
        pivot = trait_df.pivot(index="trait", columns="model", values="pearson")
        p = out / "per_trait_pearson.png"
        ax = pivot.plot(kind="bar", figsize=(12, 5), rot=0)
        ax.set_title("Module 3 — Pearson per graphology dimension", fontweight="bold")
        ax.set_ylabel("Pearson r")
        ax.legend(fontsize=6, loc="lower right")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        saved.append(p)

    if clf_csv.is_file():
        clf_df = pd.read_csv(clf_csv)
        for metric, ylabel in (
            ("accuracy_mean", "Accuracy"),
            ("roc_auc_mean", "ROC-AUC"),
            ("f1_mean", "F1"),
        ):
            p = M3_CLF / f"{metric}_bar.png"
            bar_compare(
                clf_df,
                metric,
                f"Module 3 — Mean {ylabel} (median split)",
                p,
                ylabel,
            )
            saved.append(p)

        p = M3_CLF / "models_comparison_classification.png"
        models_comparison_grouped(
            clf_df,
            ["accuracy_mean", "roc_auc_mean", "f1_mean"],
            "Module 3 — Classification comparison (median split)",
            p,
            ylabels={
                "accuracy_mean": "Accuracy",
                "roc_auc_mean": "ROC-AUC",
                "f1_mean": "F1",
            },
        )
        saved.append(p)

        p = out / "models_comparison_all_metrics.png"
        merged = df[["model", "pearson", "mae"]].merge(
            clf_df[["model", "accuracy_mean", "roc_auc_mean"]],
            on="model",
        )
        models_comparison_grouped(
            merged,
            ["pearson", "mae", "accuracy_mean", "roc_auc_mean"],
            "Module 3 — Regression + classification overview",
            p,
            ylabels={
                "pearson": "Pearson r",
                "mae": "MAE",
                "accuracy_mean": "Accuracy",
                "roc_auc_mean": "ROC-AUC",
            },
            higher_is_better={
                "pearson": True,
                "mae": False,
                "accuracy_mean": True,
                "roc_auc_mean": True,
            },
        )
        saved.append(p)

    # Radar from comparison JSON if present
    json_path = out / "personality_comparison.json"
    if json_path.is_file() and trait_csv.is_file():
        traits = pd.read_csv(trait_csv)["trait"].unique().tolist()
        series = {}
        for row in json.loads(json_path.read_text(encoding="utf-8")):
            name = row["model"].split("(")[0].strip()
            vals = [row.get(f"pearson_{t}", 0) for t in traits]
            if vals:
                series[f"{name} (per-trait r)"] = vals
        if series:
            p = out / "radar_per_trait_pearson.png"
            radar_trait_comparison(
                traits,
                series,
                "Per-trait Pearson by model",
                p,
            )
            saved.append(p)

    manifest = out / "plots_manifest.json"
    manifest.write_text(
        json.dumps({"regression_plots": [str(x.relative_to(out)) for x in saved if out in x.parents or x.parent == out], "classification_plots": [str(x.relative_to(out)) for x in saved if M3_CLF in x.parents]}, indent=2),
        encoding="utf-8",
    )
    print(f"  Module 3 plots → {out} (+ classification/) — {len(saved)} figures")
    return saved


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Regenerate evaluation bar charts from CSV")
    p.add_argument("--module", choices=("2", "3", "all"), default="all")
    args = p.parse_args()
    if args.module in ("2", "all"):
        plot_module2()
    if args.module in ("3", "all"):
        plot_module3()


if __name__ == "__main__":
    main()
