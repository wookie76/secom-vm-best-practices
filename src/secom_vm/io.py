from __future__ import annotations

from pathlib import Path

import pandas as pd

from secom_vm.constants import LABEL_RAW_COL, SAMPLE_ID_COL, TARGET_COL, TIMESTAMP_COL


def load_features(path: Path) -> pd.DataFrame:
    """Load raw SECOM feature matrix and assign stable sensor names."""
    features = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        na_values=["NaN"],
        engine="c",
    )
    features.columns = [f"sensor_{i:03d}" for i in range(features.shape[1])]
    return features


def load_labels(path: Path) -> pd.DataFrame:
    """Load labels, parse timestamp, and normalize failure target."""
    labels = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        quotechar='"',
        engine="c",
        names=[LABEL_RAW_COL, TIMESTAMP_COL],
    )
    labels[TIMESTAMP_COL] = pd.to_datetime(
        labels[TIMESTAMP_COL],
        format="%d/%m/%Y %H:%M:%S",
        errors="raise",
    )
    labels[TARGET_COL] = labels[LABEL_RAW_COL].map({-1: 0, 1: 1})

    if labels[TARGET_COL].isna().any():
        bad = labels.loc[labels[TARGET_COL].isna(), LABEL_RAW_COL].unique()
        raise ValueError(f"Unexpected labels found: {bad}")

    labels[TARGET_COL] = labels[TARGET_COL].astype("int8")
    return labels


def combine_secom(features_path: Path, labels_path: Path) -> pd.DataFrame:
    """Combine SECOM features and labels into one audit-ready frame."""
    features = load_features(features_path)
    labels = load_labels(labels_path)

    if len(features) != len(labels):
        raise ValueError(f"Row mismatch: features={len(features)}, labels={len(labels)}")

    sample_id = pd.Series(range(len(features)), name=SAMPLE_ID_COL)
    combined = pd.concat(
        [sample_id, labels[[TIMESTAMP_COL, LABEL_RAW_COL, TARGET_COL]], features],
        axis=1,
    )

    if not combined[SAMPLE_ID_COL].is_unique:
        raise ValueError("sample_id is not unique")

    return combined


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
