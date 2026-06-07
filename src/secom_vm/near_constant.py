from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from secom_vm.audit import normalize_binary_target
from secom_vm.constants import TARGET_COL, TIMESTAMP_COL


@dataclass(frozen=True)
class NearConstantResult:
    audit: pd.DataFrame
    flag_candidates: pd.DataFrame
    drop_candidates: pd.DataFrame
    summary: pd.DataFrame


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def load_near_constant_features(feature_audit_path: Path) -> list[str]:
    audit = pd.read_csv(feature_audit_path)
    if "feature" not in audit.columns:
        raise ValueError(f"{feature_audit_path} must contain column: feature")

    if "bad_missing_or_same" in audit.columns:
        mask = audit["bad_missing_or_same"].astype(bool)
    elif "gt_threshold_same" in audit.columns:
        mask = audit["gt_threshold_same"].astype(bool)
    else:
        raise ValueError(
            f"{feature_audit_path} must contain bad_missing_or_same or gt_threshold_same"
        )

    return sorted(dict.fromkeys(audit.loc[mask, "feature"].astype(str).tolist()))


def analyze_near_constant_features(
    df: pd.DataFrame,
    features: list[str],
    *,
    target_col: str = TARGET_COL,
    min_rare_rows: int = 3,
    min_rare_fails: int = 2,
    min_lift: float = 1.5,
) -> NearConstantResult:
    y = normalize_binary_target(df[target_col], target_col)
    global_fail_rate = float(y.mean())
    rows: list[dict[str, object]] = []

    for feature in features:
        if feature not in df.columns:
            continue
        s = df[feature]
        counts = s.value_counts(dropna=False)
        if counts.empty:
            continue

        mode_value = counts.index[0]
        mode_mask = s.eq(mode_value) if not pd.isna(mode_value) else s.isna()
        rare_mask = ~mode_mask

        mode_rows = int(mode_mask.sum())
        rare_rows = int(rare_mask.sum())
        fail_mode = int(y[mode_mask].sum())
        fail_rare = int(y[rare_mask].sum())
        fail_rate_mode = _safe_div(fail_mode, mode_rows)
        fail_rate_rare = _safe_div(fail_rare, rare_rows)
        lift_vs_global = _safe_div(fail_rate_rare, global_fail_rate)
        lift_vs_mode = _safe_div(fail_rate_rare, fail_rate_mode)

        keep_as_flag = (
            rare_rows >= min_rare_rows
            and fail_rare >= min_rare_fails
            and lift_vs_global >= min_lift
        )
        rows.append(
            {
                "feature": feature,
                "top_value": mode_value,
                "top_value_pct": _safe_div(mode_rows, len(df)),
                "rare_rows": rare_rows,
                "rare_pct": _safe_div(rare_rows, len(df)),
                "fail_mode": fail_mode,
                "fail_rare": fail_rare,
                "fail_rate_mode": fail_rate_mode,
                "fail_rate_rare": fail_rate_rare,
                "rare_lift_vs_global": lift_vs_global,
                "rare_lift_vs_mode": lift_vs_mode,
                "keep_as_rare_value_flag": keep_as_flag,
            }
        )

    audit = pd.DataFrame(rows)
    if audit.empty:
        summary = pd.DataFrame(
            [
                {
                    "features_checked": 0,
                    "flag_candidates": 0,
                    "drop_candidates": 0,
                    "global_fail_rate": global_fail_rate,
                }
            ]
        )
        return NearConstantResult(audit, audit.copy(), audit.copy(), summary)

    audit = audit.sort_values(
        ["keep_as_rare_value_flag", "rare_lift_vs_global", "fail_rare", "rare_rows"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    flag_candidates = audit.loc[audit["keep_as_rare_value_flag"]].copy()
    drop_candidates = audit.loc[~audit["keep_as_rare_value_flag"]].copy()
    summary = pd.DataFrame(
        [
            {
                "features_checked": int(len(audit)),
                "flag_candidates": int(len(flag_candidates)),
                "drop_candidates": int(len(drop_candidates)),
                "global_fail_rate": global_fail_rate,
                "timestamp_present": TIMESTAMP_COL in df.columns,
            }
        ]
    )
    return NearConstantResult(audit, flag_candidates, drop_candidates, summary)


def write_near_constant_result(result: NearConstantResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    result.audit.to_csv(out_dir / "near_constant_lift_audit.csv", index=False)
    result.flag_candidates.to_csv(out_dir / "near_constant_flag_candidates.csv", index=False)
    result.drop_candidates[["feature"]].to_csv(
        out_dir / "near_constant_drop_candidates.csv", index=False
    )
    result.summary.to_csv(out_dir / "near_constant_lift_summary.csv", index=False)
