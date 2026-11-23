"""Confidence calibration: isotonic regression raw score -> P(field correct), plus ECE.

The calibrator is fitted by evals/ on a held-out split and saved as JSON so the
runtime pipeline needs no sklearn pickle. Thresholds for auto-acceptance are chosen on
calibrated probabilities against a target field precision (e.g. 99 %).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Calibrator:
    def __init__(self, xs: list[float] | None = None, ys: list[float] | None = None, name: str = "identity"):
        self.xs, self.ys, self.name = xs, ys, name

    def __call__(self, p: float) -> float:
        if not self.xs:
            return float(p)
        return float(np.interp(p, self.xs, self.ys))

    @classmethod
    def fit(cls, scores, correct, name: str = "isotonic") -> "Calibrator":
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(np.asarray(scores, float), np.asarray(correct, float))
        return cls(list(map(float, iso.X_thresholds_)), list(map(float, iso.y_thresholds_)), name)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"name": self.name, "xs": self.xs, "ys": self.ys}))

    @classmethod
    def load(cls, path: Path) -> "Calibrator":
        if not path.exists():
            return cls()
        d = json.loads(path.read_text())
        return cls(d["xs"], d["ys"], d.get("name", "isotonic"))


def ece(probs, correct, n_bins: int = 10) -> tuple[float, list[dict]]:
    probs, correct = np.asarray(probs, float), np.asarray(correct, float)
    bins = np.linspace(0, 1, n_bins + 1)
    total, rows = 0.0, []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (probs >= lo) & ((probs < hi) if hi < 1 else (probs <= hi))
        if not m.any():
            continue
        conf, acc = probs[m].mean(), correct[m].mean()
        total += m.mean() * abs(conf - acc)
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "confidence": round(float(conf), 4),
                     "accuracy": round(float(acc), 4)})
    return float(total), rows


def threshold_for_precision(probs, correct, target: float = 0.99, min_support: int = 20) -> float | None:
    """Smallest threshold whose accepted set reaches `target` precision (None if unreachable)."""
    probs, correct = np.asarray(probs, float), np.asarray(correct, float)
    order = np.argsort(-probs)
    p_sorted, c_sorted = probs[order], correct[order]
    cum_prec = np.cumsum(c_sorted) / np.arange(1, len(c_sorted) + 1)
    best = None
    for i in range(len(p_sorted)):
        end_of_tie = i == len(p_sorted) - 1 or p_sorted[i + 1] < p_sorted[i]
        if end_of_tie and i + 1 >= min_support and cum_prec[i] >= target:
            best = p_sorted[i]
    return None if best is None else float(best)
