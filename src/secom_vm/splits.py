from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


@dataclass(frozen=True)
class TimeFold:
    fold: int
    train_idx: np.ndarray
    valid_idx: np.ndarray
    positives_train: int
    positives_valid: int
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str
    skipped: bool
    skip_reason: str


def time_ordered_folds(
    timestamps: pd.Series,
    y: pd.Series,
    *,
    folds: int = 5,
    gap: int = 0,
    min_train_positives: int = 1,
    min_valid_positives: int = 1,
) -> list[TimeFold]:
    order = np.argsort(pd.to_datetime(timestamps).to_numpy(), kind="mergesort")
    y_ordered = y.iloc[order].reset_index(drop=True)
    ts_ordered = pd.to_datetime(timestamps.iloc[order]).reset_index(drop=True)

    splitter = TimeSeriesSplit(n_splits=folds, gap=gap)
    results: list[TimeFold] = []
    for fold, (train_local, valid_local) in enumerate(splitter.split(y_ordered), start=1):
        train_idx = order[train_local]
        valid_idx = order[valid_local]
        pos_train = int(y_ordered.iloc[train_local].sum())
        pos_valid = int(y_ordered.iloc[valid_local].sum())
        skip_reason = ""
        if pos_train < min_train_positives:
            skip_reason = f"train positives {pos_train} < {min_train_positives}"
        elif pos_valid < min_valid_positives:
            skip_reason = f"valid positives {pos_valid} < {min_valid_positives}"

        results.append(
            TimeFold(
                fold=fold,
                train_idx=train_idx,
                valid_idx=valid_idx,
                positives_train=pos_train,
                positives_valid=pos_valid,
                train_start=str(ts_ordered.iloc[train_local].min()),
                train_end=str(ts_ordered.iloc[train_local].max()),
                valid_start=str(ts_ordered.iloc[valid_local].min()),
                valid_end=str(ts_ordered.iloc[valid_local].max()),
                skipped=bool(skip_reason),
                skip_reason=skip_reason,
            )
        )
    return results
