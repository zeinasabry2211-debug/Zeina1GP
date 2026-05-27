"""Graphology rules with IAM calibration (keep in sync with zeina-gp module3/trait_rules.py)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

TRAIT_NAMES = [
    "Openness",
    "Conscientiousness",
    "Extraversion",
    "Agreeableness",
    "Neuroticism",
]

TRAIT_SIGNALS: list[list[tuple[int, float]]] = [
    [(2, 0.35), (9, 0.30), (8, 0.25), (6, 0.10)],
    [(3, 0.35), (4, -0.30), (2, -0.20), (5, -0.15)],
    [(3, 0.30), (0, 0.25), (1, 0.25), (8, 0.20)],
    [(5, -0.40), (2, -0.25), (4, 0.20), (7, 0.15)],
    [(4, 0.40), (2, 0.30), (5, 0.20), (9, 0.10)],
]

DEFAULT_CALIBRATOR_PATH = Path(__file__).resolve().parent / "models" / "zeina" / "trait_calibrator.pkl"


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


class TraitCalibrator:
    def __init__(self, feat_lo, feat_hi, trait_lo, trait_hi):
        self.feat_lo = feat_lo.astype(np.float32)
        self.feat_hi = feat_hi.astype(np.float32)
        self.trait_lo = trait_lo.astype(np.float32)
        self.trait_hi = trait_hi.astype(np.float32)

    @classmethod
    def fit(cls, all_features: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0):
        feat_lo = np.percentile(all_features, low_pct, axis=0)
        feat_hi = np.percentile(all_features, high_pct, axis=0)
        normed = cls._norm_matrix(all_features, feat_lo, feat_hi)
        trait_lo, trait_hi = [], []
        for signals in TRAIT_SIGNALS:
            raw = cls._raw_scores(normed, signals)
            trait_lo.append(np.percentile(raw, low_pct))
            trait_hi.append(np.percentile(raw, high_pct))
        return cls(feat_lo, feat_hi, np.array(trait_lo), np.array(trait_hi))

    @staticmethod
    def _norm_matrix(X, lo, hi):
        return np.clip((X - lo) / (hi - lo + 1e-6), 0.0, 1.0)

    @staticmethod
    def _norm_vec(features, lo, hi):
        return np.clip((features - lo) / (hi - lo + 1e-6), 0.0, 1.0)

    @staticmethod
    def _raw_scores(normed, signals):
        if normed.ndim == 1:
            return sum(normed[i] * w for i, w in signals)
        out = np.zeros(len(normed), dtype=np.float32)
        for i, w in signals:
            out += normed[:, i] * w
        return out

    def traits_from_features(self, features: np.ndarray) -> np.ndarray:
        normed = self._norm_vec(features, self.feat_lo, self.feat_hi)
        traits = []
        for j, signals in enumerate(TRAIT_SIGNALS):
            raw = float(self._raw_scores(normed, signals))
            lo, hi = float(self.trait_lo[j]), float(self.trait_hi[j])
            traits.append(_clamp01((raw - lo) / (hi - lo)) if hi - lo >= 1e-6 else 0.5)
        return np.array(traits, dtype=np.float32)

    @classmethod
    def load(cls, path: Path | None = None):
        path = Path(path or DEFAULT_CALIBRATOR_PATH)
        with open(path, "rb") as f:
            return pickle.load(f)


def load_calibrator(path: Path | None = None):
    path = Path(path or DEFAULT_CALIBRATOR_PATH)
    if not path.exists():
        return None
    return TraitCalibrator.load(path)


def traits_uncalibrated(features: np.ndarray) -> np.ndarray:
    """Fixed formula without IAM percentile calibration (thesis baseline)."""
    speed, ink, slant, pressure = features[0], features[1], features[2], features[3]
    spacing, baseline, density = features[4], features[5], features[8]
    size_var = features[9]
    return np.array(
        [
            _clamp01(0.30 + 0.12 * slant + 0.015 * density + 0.08 * size_var),
            _clamp01(0.55 - 0.08 * slant - 0.006 * spacing + 0.05 * pressure),
            _clamp01(0.25 + 0.06 * pressure + 0.004 * speed + 0.05 * ink),
            _clamp01(0.50 - 0.05 * baseline - 0.03 * slant),
            _clamp01(0.20 + 0.008 * spacing + 0.10 * slant + 0.04 * baseline),
        ],
        dtype=np.float32,
    )


def traits_from_features(features: np.ndarray, calibrator=None) -> np.ndarray:
    if calibrator is None:
        calibrator = load_calibrator()
    if calibrator is not None:
        return calibrator.traits_from_features(features)
    return traits_uncalibrated(features)
