from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from secom_vm.constants import (
    DROP_ALWAYS,
    LABEL_RAW_COL,
    SAMPLE_ID_COL,
    TARGET_COL,
    TIMESTAMP_COL,
)


@dataclass(frozen=True)
class FeatureAuditResult:
    audit: pd.DataFrame
    bad_features: pd.DataFrame
    timestamp_audit: dict[str, object]
    summary: dict[str, object]


def sensor_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col not in DROP_ALWAYS and col.startswith("sensor_")]


def normalize_binary_target(s: pd.Series, target_name: str = TARGET_COL) -> pd.Series:
    values = pd.to_numeric(s, errors="raise")
    if values.isna().any():
        raise ValueError(f"{target_name} contains missing values")
    unique = set(values.unique().tolist())
    if not unique.issubset({0, 1, 0.0, 1.0, False, True}):
        raise ValueError(f"{target_name} must be binary 0/1. Found: {sorted(unique)}")
    return values.astype(np.int8)


def audit_timestamp(df: pd.DataFrame) -> dict[str, object]:
    if TIMESTAMP_COL not in df.columns:
        return {"timestamp_present": False}

    ts = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
    result: dict[str, object] = {
        "timestamp_present": True,
        "timestamp_parse_valid_pct": float(ts.notna().mean()),
        "timestamp_unique_pct": float(ts.nunique(dropna=True) / max(len(ts), 1)),
        "timestamp_monotonic_increasing": bool(ts.dropna().is_monotonic_increasing),
    }

    if SAMPLE_ID_COL in df.columns:
        sample_id = pd.to_numeric(df[SAMPLE_ID_COL], errors="coerce")
        result["sample_id_timestamp_rank_corr"] = float(sample_id.rank().corr(ts.rank()))
    else:
        result["sample_id_timestamp_rank_corr"] = None

    corr = result["sample_id_timestamp_rank_corr"]
    strong_order = (
        result["timestamp_unique_pct"] > 0.95
        and result["timestamp_monotonic_increasing"] is True
        and corr is not None
        and float(corr) > 0.99
    )
    result["timestamp_strongly_encodes_row_order"] = bool(strong_order)
    return result


def audit_features(
    df: pd.DataFrame,
    *,
    bad_threshold: float = 0.95,
    target_col: str = TARGET_COL,
) -> FeatureAuditResult:
    if target_col not in df.columns:
        raise ValueError(f"Target column not found: {target_col}")
    _ = normalize_binary_target(df[target_col], target_col)

    feature_cols = [col for col in df.columns if col not in DROP_ALWAYS]
    rows: list[dict[str, object]] = []

    for col in feature_cols:
        s = df[col]
        n_rows = len(s)
        n_missing = int(s.isna().sum())
        missing_pct = n_missing / max(n_rows, 1)
        value_counts = s.value_counts(dropna=False)
        top_value_count = int(value_counts.iloc[0]) if not value_counts.empty else 0
        top_value_pct = top_value_count / max(n_rows, 1)
        n_distinct_non_null = int(s.nunique(dropna=True))

        rows.append(
            {
                "feature": col,
                "n_rows": n_rows,
                "n_missing": n_missing,
                "missing_pct": missing_pct,
                "n_distinct_non_null": n_distinct_non_null,
                "top_value_count": top_value_count,
                "top_value_pct": top_value_pct,
                "gt_threshold_missing": missing_pct > bad_threshold,
                "gt_threshold_same": top_value_pct > bad_threshold,
                "constant_non_null": n_distinct_non_null <= 1,
            }
        )

    audit = pd.DataFrame(rows)
    audit["bad_missing_or_same"] = audit["gt_threshold_missing"] | audit["gt_threshold_same"]
    audit = audit.sort_values(
        ["bad_missing_or_same", "missing_pct", "top_value_pct", "feature"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    bad = audit.loc[audit["bad_missing_or_same"]].copy()

    timestamp_result = audit_timestamp(df)
    summary = {
        "total_columns": int(len(df.columns)),
        "candidate_features": int(len(feature_cols)),
        "gt_threshold_missing": int(audit["gt_threshold_missing"].sum()),
        "gt_threshold_same": int(audit["gt_threshold_same"].sum()),
        "bad_missing_or_same": int(len(bad)),
        "target_positive_rate": float(normalize_binary_target(df[target_col]).mean()),
        **timestamp_result,
    }
    return FeatureAuditResult(audit=audit, bad_features=bad, timestamp_audit=timestamp_result, summary=summary)


def write_feature_audit(result: FeatureAuditResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    result.audit.to_csv(out_dir / "feature_missing_same_audit.csv", index=False)
    result.bad_features.to_csv(out_dir / "bad_missing_or_same_features.csv", index=False)
    pd.DataFrame([result.summary]).to_csv(out_dir / "feature_audit_summary.csv", index=False)
