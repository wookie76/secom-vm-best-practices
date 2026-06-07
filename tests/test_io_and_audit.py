from __future__ import annotations

from pathlib import Path

import pandas as pd

from secom_vm.audit import audit_features
from secom_vm.io import combine_secom
from secom_vm.near_constant import analyze_near_constant_features


def test_combine_secom(tmp_path: Path) -> None:
    features = tmp_path / "secom.data"
    labels = tmp_path / "secom_labels.data"
    features.write_text("1.0 2.0 NaN\n3.0 4.0 5.0\n", encoding="utf-8")
    labels.write_text('-1 "01/01/2008 00:00:00"\n1 "01/01/2008 00:01:00"\n', encoding="utf-8")

    df = combine_secom(features, labels)

    assert list(df.columns[:4]) == ["sample_id", "timestamp", "label_raw", "target_fail"]
    assert list(df["target_fail"]) == [0, 1]
    assert df["sensor_002"].isna().sum() == 1


def test_audit_features_flags_timestamp_order() -> None:
    df = pd.DataFrame(
        {
            "sample_id": [0, 1, 2, 3],
            "timestamp": pd.date_range("2020-01-01", periods=4, freq="min"),
            "label_raw": [-1, -1, 1, -1],
            "target_fail": [0, 0, 1, 0],
            "sensor_000": [1, 1, 1, 1],
            "sensor_001": [0, 1, 0, 1],
        }
    )

    result = audit_features(df, bad_threshold=0.95)

    assert result.summary["gt_threshold_same"] == 1
    assert result.summary["timestamp_strongly_encodes_row_order"] is True
    assert result.bad_features["feature"].tolist() == ["sensor_000"]


def test_near_constant_lift_finds_flag_candidate() -> None:
    df = pd.DataFrame(
        {
            "target_fail": [0, 0, 0, 0, 1, 1],
            "sensor_000": [7, 7, 7, 7, 9, 9],
        }
    )

    result = analyze_near_constant_features(
        df,
        ["sensor_000"],
        min_rare_rows=2,
        min_rare_fails=2,
        min_lift=1.5,
    )

    assert len(result.flag_candidates) == 1
    assert result.flag_candidates.iloc[0]["feature"] == "sensor_000"
