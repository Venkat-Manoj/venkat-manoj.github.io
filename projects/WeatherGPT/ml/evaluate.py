"""Evaluation metrics and calibration diagnostics for short-term rainfall prediction."""
from __future__ import annotations

from typing import Any
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute Precision, Recall, F1, PR-AUC, Brier score, and calibration summary."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    brier = float(brier_score_loss(y_true, y_prob))

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=5, strategy="uniform")
    bins = [
        {"mean_predicted_prob": round(float(pp), 4), "observed_fraction": round(float(pt), 4)}
        for pt, pp in zip(prob_true, prob_pred)
    ]
    ece = float(np.mean(np.abs(prob_true - prob_pred))) if len(prob_true) else 0.0

    return {
        "threshold": round(float(threshold), 3),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "expected_calibration_error": round(ece, 4),
        "calibration_bins": bins,
        "positive_support": int(y_true.sum()),
        "total_samples": int(len(y_true)),
    }


def select_best_f1_threshold(y_val: np.ndarray, val_prob: np.ndarray) -> float:
    """Select probability threshold maximizing F1 on the validation split (never test)."""
    best_th = 0.5
    best_f1 = -1.0
    for th in np.linspace(0.15, 0.85, 15):
        score = f1_score(y_val, (val_prob >= th).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_th = float(th)
    return round(best_th, 3)
