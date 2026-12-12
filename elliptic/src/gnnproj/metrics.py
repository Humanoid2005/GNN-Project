"""Evaluation metrics. The positive class is 1 (illicit)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict:
    """`prob` is P(illicit). Returns threshold-based and threshold-free metrics."""
    pred = (prob >= threshold).astype(int)
    out = {
        "illicit_f1": f1_score(y_true, pred, pos_label=1, zero_division=0),
        "illicit_precision": precision_score(y_true, pred, pos_label=1, zero_division=0),
        "illicit_recall": recall_score(y_true, pred, pos_label=1, zero_division=0),
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
        "n": int(len(y_true)),
        "n_illicit": int(y_true.sum()),
    }
    if 0 < y_true.sum() < len(y_true):
        out["pr_auc"] = average_precision_score(y_true, prob)
        out["roc_auc"] = roc_auc_score(y_true, prob)
    else:
        out["pr_auc"] = out["roc_auc"] = float("nan")
    return {k: float(v) if not isinstance(v, int) else v for k, v in out.items()}


def best_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Threshold that maximises illicit F1 (use on validation data only)."""
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])]) if len(thresholds) else 0.5


def temporal_breakdown(
    y_true: np.ndarray, prob: np.ndarray, timestep: np.ndarray, threshold: float, shutdown_step: int
) -> dict:
    """Per-timestep illicit F1 plus metrics before / after the dark-market shutdown."""
    per_step = {}
    for t in np.unique(timestep):
        m = timestep == t
        pred = (prob[m] >= threshold).astype(int)
        per_step[int(t)] = {
            "illicit_f1": float(f1_score(y_true[m], pred, pos_label=1, zero_division=0)),
            "n_illicit": int(y_true[m].sum()),
            "n": int(m.sum()),
        }
    pre, post = timestep < shutdown_step, timestep >= shutdown_step
    return {
        "per_timestep": per_step,
        "pre_shutdown": classification_metrics(y_true[pre], prob[pre], threshold) if pre.any() else None,
        "post_shutdown": classification_metrics(y_true[post], prob[post], threshold) if post.any() else None,
    }
