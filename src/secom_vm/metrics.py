from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score

from secom_vm.constants import CAPACITY_LEVELS


def recall_at_capacity(y_true: np.ndarray, scores: np.ndarray, capacity: float) -> float:
    if len(y_true) != len(scores):
        raise ValueError("y_true and scores length mismatch")
    positives = int(np.sum(y_true == 1))
    if positives == 0:
        return float("nan")
    k = max(1, int(np.ceil(len(y_true) * capacity)))
    order = np.argsort(-scores, kind="mergesort")[:k]
    return float(np.sum(y_true[order] == 1) / positives)


def capacity_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    capacities: tuple[float, ...] = CAPACITY_LEVELS,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "capacity": capacities,
            "recall": [recall_at_capacity(y_true, scores, c) for c in capacities],
        }
    )


def binary_rank_summary(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    pred_05 = (scores >= 0.5).astype(int)
    out = {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "balanced_accuracy_0_5": float(balanced_accuracy_score(y_true, pred_05)),
    }
    for cap in CAPACITY_LEVELS:
        out[f"recall_at_{int(cap * 100)}pct"] = recall_at_capacity(y_true, scores, cap)
    return out
