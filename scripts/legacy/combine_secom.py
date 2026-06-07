from __future__ import annotations

from pathlib import Path

import pandas as pd

FEATURES_PATH = Path("secom.data")
LABELS_PATH = Path("secom_labels.data")
OUTPUT_PATH = Path("secom_combined.csv")


def load_features(path: Path) -> pd.DataFrame:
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
    labels = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        quotechar='"',
        engine="c",
        names=["label_raw", "timestamp"],
    )

    labels["timestamp"] = pd.to_datetime(
        labels["timestamp"],
        format="%d/%m/%Y %H:%M:%S",
        errors="raise",
    )

    labels["target_fail"] = labels["label_raw"].map({-1: 0, 1: 1})

    if labels["target_fail"].isna().any():
        bad = labels.loc[labels["target_fail"].isna(), "label_raw"].unique()
        raise ValueError(f"Unexpected labels found: {bad}")

    labels["target_fail"] = labels["target_fail"].astype("int8")
    return labels


def combine_secom(features_path: Path, labels_path: Path) -> pd.DataFrame:
    features = load_features(features_path)
    labels = load_labels(labels_path)

    if len(features) != len(labels):
        raise ValueError(
            f"Row mismatch: features={len(features)}, labels={len(labels)}"
        )

    sample_id = pd.Series(range(len(features)), name="sample_id")

    combined = pd.concat(
        [
            sample_id,
            labels[["timestamp", "label_raw", "target_fail"]],
            features,
        ],
        axis=1,
    )

    if not combined["sample_id"].is_unique:
        raise ValueError("sample_id is not unique")

    return combined


def main() -> None:
    combined = combine_secom(FEATURES_PATH, LABELS_PATH)
    combined.to_csv(OUTPUT_PATH, index=False)

    print(f"Wrote: {OUTPUT_PATH}")
    print(f"Shape: {combined.shape}")
    print()
    print("Target distribution:")
    print(combined["target_fail"].value_counts().sort_index())
    print()
    print("Missing cells:")
    print(int(combined.isna().sum().sum()))
    print()
    print("Timestamp range:")
    print(combined["timestamp"].min(), "to", combined["timestamp"].max())


if __name__ == "__main__":
    main()
