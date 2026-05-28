"""
Load IAM-line train split → 16-D feature matrix (with optional disk cache).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "iam_train_features"
IAM_TRAIN_SIZE = 6482  # Teklia/IAM-line train split


def load_iam_features(
    max_samples: int = 0,
    *,
    use_cache: bool = True,
    refresh_cache: bool = False,
) -> tuple[np.ndarray, list[int]]:
    """
    Load features from Teklia/IAM-line train split.

    max_samples: 0 or negative = entire train split (~6482 rows).
    Each row = one line image → vector shape (16,).
    """
    limit = None if max_samples is None or max_samples <= 0 else max_samples
    tag = "all" if limit is None else str(limit)
    cache_npz = CACHE_DIR / f"features_{tag}.npz"
    cache_meta = CACHE_DIR / f"features_{tag}.meta.json"

    if use_cache and not refresh_cache and cache_npz.is_file():
        data = np.load(cache_npz)
        ids = data["ids"].tolist()
        print(f"  Loaded cached features {cache_npz} shape={data['X'].shape}")
        return data["X"], ids

    from datasets import load_dataset

    from graphology import extract_features_from_pil

    ds = load_dataset("Teklia/IAM-line", split="train")
    total = len(ds) if limit is None else min(limit, len(ds))
    print(f"  Extracting features from IAM-line train ({total} lines)…")

    features: list[np.ndarray] = []
    ids: list[int] = []
    for i, row in enumerate(ds):
        if limit is not None and len(features) >= limit:
            break
        img = row.get("image")
        if img is None:
            continue
        if hasattr(img, "convert"):
            img = img.convert("RGB")
        features.append(extract_features_from_pil(img))
        ids.append(i)
        n = len(features)
        if n % 500 == 0:
            print(f"    … {n}/{total}")

    X = np.vstack(features)
    print(f"  Done: {X.shape[0]} rows × {X.shape[1]} features")

    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_npz, X=X, ids=np.array(ids, dtype=np.int32))
        cache_meta.write_text(
            json.dumps(
                {
                    "split": "train",
                    "n_rows": int(X.shape[0]),
                    "n_features": int(X.shape[1]),
                    "dataset": "Teklia/IAM-line",
                    "max_samples": limit,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"  Cached → {cache_npz}")

    return X, ids
