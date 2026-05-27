#!/usr/bin/env python3
"""
Run full thesis evaluation (Modules 1–3) and write a summary report.

Usage (from ai-service/):
  .venv\\Scripts\\python evaluation\\run_all.py
  .venv\\Scripts\\python evaluation\\run_all.py --module 2
  .venv\\Scripts\\python evaluation\\run_all.py --ocr-samples 80   # faster OCR smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS_ROOT = ROOT / "evaluation" / "results"


def write_report(sections: list[str]) -> None:
    path = RESULTS_ROOT / "THESIS_EVAL_REPORT.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Zeina1GP — Thesis evaluation report\n\n"
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n\n"
        "Compare each **primary model** (your system) against **two baselines** per module.\n\n"
    )
    path.write_text(header + "\n".join(sections), encoding="utf-8")
    print(f"\nReport: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Zeina thesis model comparison")
    parser.add_argument("--module", type=int, choices=[1, 2, 3], help="Run one module only")
    parser.add_argument("--ocr-samples", type=int, default=150, help="IAM lines for OCR eval")
    parser.add_argument("--personality-samples", type=int, default=2000)
    parser.add_argument("--skip-ocr", action="store_true", help="Skip slow Module 1")
    args = parser.parse_args()

    sections: list[str] = []
    modules_ran: list[str] = []

    def should_run(module_num: int) -> bool:
        return args.module is None or args.module == module_num

    if should_run(1) and not args.skip_ocr:
        print("\n=== Module 1: OCR (IAM-line) ===\n", flush=True)
        from evaluation.eval_module1_ocr import evaluate as eval_ocr

        r1 = eval_ocr(max_samples=args.ocr_samples)
        modules_ran.append("1-OCR")
        sections.append(
            "## Module 1 — Handwriting OCR\n\n"
            "| Model | CER ↓ | WER ↓ | Exact match ↑ |\n|-------|------|------|---------------|\n"
            + "\n".join(
                f"| {s['model']} | {s['cer_mean']:.4f} | {s['wer_mean']:.4f} | {s['exact_match_rate']:.4f} |"
                for s in r1["summary"]
            )
            + f"\n\nPlots: `{r1['results_dir']}/`\n"
        )

    if should_run(2):
        print("\n=== Module 2: Semantic grading (STS-B test) ===\n", flush=True)
        from evaluation.eval_module2_semantic import evaluate as eval_sem

        r2 = eval_sem()
        modules_ran.append("2-semantic")
        sections.append(
            "## Module 2 — Semantic similarity (STS-B)\n\n"
            "| Model | Pearson ↑ | Spearman ↑ | MAE ↓ |\n|-------|------------|-------------|------|\n"
            + "\n".join(
                f"| {s['model']} | {s['pearson']:.4f} | {s['spearman']:.4f} | {s['mae']:.4f} |"
                for s in r2["summary"]
            )
            + f"\n\nPlots: `{r2['results_dir']}/`\n"
        )

    if should_run(3):
        print("\n=== Module 3: Graphology personality (IAM) ===\n", flush=True)
        from evaluation.eval_module3_personality import evaluate as eval_pers

        r3 = eval_pers(max_samples=args.personality_samples)
        modules_ran.append("3-personality")
        sections.append(
            "## Module 3 — Graphology traits (vs IAM rule labels)\n\n"
            "| Model | Mean trait Pearson ↑ | MAE ↓ |\n|-------|---------------------|------|\n"
            + "\n".join(
                f"| {s['model']} | {s['mean_trait_pearson']:.4f} | {s['mae']:.4f} |"
                for s in r3["summary"]
            )
            + f"\n\nPer-trait CSV: `{r3['results_dir']}/personality_per_trait.csv`\n"
        )

    sections.append(
        "## Thesis wording (suggested)\n\n"
        "- **M1:** Report CER/WER on IAM-line; argue finetuned TrOCR + line detection vs zero-shot baselines.\n"
        "- **M2:** Report Pearson/Spearman on STS-B; primary = Siamese BERT fine-tuned; baselines = MiniLM, TF-IDF.\n"
        "- **M3:** Report correlation with IAM-calibrated rule labels (calibrator fit on train split); primary = MLP; baselines = uncalibrated formula, ridge regression.\n"
        "- Production OCR (Groq) can be discussed qualitatively or evaluated separately with API key + `--include-groq` (optional extension).\n"
    )

    if not modules_ran:
        print(
            "[ERROR] No evaluation modules ran. "
            "Check cwd (run from ai-service/) and flags (--skip-ocr / --module)."
        )
        return 1

    write_report(sections)
    meta = RESULTS_ROOT / "run_meta.json"
    meta.write_text(
        json.dumps(
            {
                "modules_ran": modules_ran,
                "ocr_samples": args.ocr_samples,
                "personality_samples": args.personality_samples,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Completed modules: {', '.join(modules_ran)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
