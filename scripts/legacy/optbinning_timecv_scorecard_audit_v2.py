#!/usr/bin/env python3
"""
Fold-local OptBinning scorecard + drift audit for SECOM-style failure prediction.

Purpose
-------
OptBinning enters as an interpretability and drift-audit challenger, not as an
XGBoost replacement.

Rules:
    - Fit binning ONLY on each training fold.
    - Transform validation fold using that fold's fitted binning process.
    - Do not fit supervised bins globally.
    - Use timestamp-group-safe time folds.
    - Compare against B_bag3 externally; this script reports its own scorecard OOF.

Outputs
-------
    optbinning_oof_summary.csv
    optbinning_fold_metrics.csv
    optbinning_oof_predictions.csv
    optbinning_bin_tables_top_features.csv
    optbinning_feature_iv_by_fold.csv
    optbinning_bin_drift_by_fold.csv
    optbinning_feature_manifest.csv
    optbinning_numeric_coercion_audit.csv
    optbinning_split_quality.csv
    optbinning_run_manifest.json

Examples
--------
Doctor:
    python optbinning_timecv_scorecard_audit.py doctor

Fast audit with top 50 features by train-fold univariate AUC:
    python optbinning_timecv_scorecard_audit.py run --fast

Stricter run:
    python optbinning_timecv_scorecard_audit.py run \
        --max-features 75 \
        --gap-groups 1 \
        --min-train-positives 20 \
        --min-valid-positives 5

Notes
-----
Requires:
    pip install optbinning
"""

from __future__ import annotations

import inspect
import json
import math
import os
import sys
import warnings
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Annotated, Iterable

import numpy as np
import pandas as pd
import typer
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator
from rich.console import Console
from rich.table import Table
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from tqdm.auto import tqdm

try:
    import optbinning
    from optbinning import BinningProcess
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "optbinning is required. Install with: pip install optbinning"
    ) from exc


APP = typer.Typer(
    add_completion=False,
    help="Run fold-local OptBinning scorecard and drift audit.",
)
CONSOLE = Console()

SEED = 314159
TARGET_COL = "target_fail"
TIMESTAMP_COL = "timestamp"
DEFAULT_INPUT = Path("secom_combined.csv")
DEFAULT_DROP_CANDIDATES = Path("near_constant_drop_candidates.csv")
DEFAULT_OUT_DIR = Path("optbinning_timecv_results")
DROP_ALWAYS = {"sample_id", "label_raw", TARGET_COL, TIMESTAMP_COL}
CAPACITY_LEVELS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20)


class FeatureRankMethod(str, Enum):
    first = "first"
    variance = "variance"
    univariate_auc = "univariate_auc"


class RunConfig(BaseModel):
    """Validated runtime config."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    input_path: Path = DEFAULT_INPUT
    drop_candidates_path: Path = DEFAULT_DROP_CANDIDATES
    out_dir: Path = DEFAULT_OUT_DIR

    target: str = TARGET_COL
    timestamp: str = TIMESTAMP_COL
    folds: int = Field(default=5, ge=2)
    seed: int = SEED

    # Time split hardening.
    gap_groups: int = Field(default=1, ge=0)
    min_train_positives: int = Field(default=20, ge=0)
    min_valid_positives: int = Field(default=5, ge=0)
    min_train_size_pct: float = Field(default=0.0, ge=0.0, lt=1.0)

    # Data gates.
    min_timestamp_valid_pct: float = Field(default=0.95, gt=0.0, le=1.0)
    max_new_numeric_nan_pct: float = Field(default=0.001, ge=0.0, le=1.0)
    require_drop_candidates: bool = True

    # Feature scope.
    max_features: int = Field(default=50, ge=1)
    feature_rank_method: FeatureRankMethod = FeatureRankMethod.univariate_auc

    # OptBinning controls.
    max_n_prebins: int = Field(default=20, ge=2)
    max_n_bins: int = Field(default=6, ge=2)
    min_bin_size: float = Field(default=0.03, ge=0.0, le=0.5)
    binning_n_jobs: int = Field(default=1)
    binning_verbose: bool = False

    # Logistic scorecard model.
    logistic_c: float = Field(default=0.5, gt=0.0)
    logistic_max_iter: int = Field(default=1000, ge=100)
    class_weight_balanced: bool = True

    # Fast mode.
    fast: bool = False
    log_level: str = "INFO"

    @field_validator("input_path")
    @classmethod
    def input_must_exist(cls, value: Path) -> Path:
        if not value.exists():
            raise ValueError(f"input file not found: {value}")
        return value

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        value = value.upper()
        allowed = {"TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR"}
        if value not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}")
        return value

    def effective(self) -> "RunConfig":
        if not self.fast:
            return self

        return self.model_copy(
            update={
                "max_features": min(self.max_features, 50),
                "max_n_prebins": min(self.max_n_prebins, 12),
                "max_n_bins": min(self.max_n_bins, 5),
                "binning_n_jobs": max(1, self.binning_n_jobs),
            }
        )


@dataclass(frozen=True)
class SplitInfo:
    fold: int
    n_train: int
    n_valid: int
    positives_train: int
    positives_valid: int
    train_start_timestamp: str
    train_end_timestamp: str
    valid_start_timestamp: str
    valid_end_timestamp: str
    train_timestamp_groups: int
    valid_timestamp_groups: int
    gap_groups: int
    skipped: bool
    skip_reason: str


@dataclass(frozen=True)
class FoldMetric:
    fold: int
    n_train: int
    n_valid: int
    positives_train: int
    positives_valid: int
    n_features_selected: int
    valid_start_timestamp: str
    valid_end_timestamp: str
    roc_auc: float
    average_precision: float
    balanced_accuracy_0_5: float
    recall_at_1pct: float
    recall_at_2pct: float
    recall_at_5pct: float
    recall_at_10pct: float
    recall_at_15pct: float
    recall_at_20pct: float


@dataclass(frozen=True)
class SummaryMetric:
    candidate: str
    n_rows_scored: int
    n_warmup_rows_unscored: int
    positives_scored: int
    positive_rate_scored: float
    mean_features_selected: float
    roc_auc: float
    average_precision: float
    balanced_accuracy_0_5: float
    recall_at_1pct: float
    recall_at_2pct: float
    recall_at_5pct: float
    recall_at_10pct: float
    recall_at_15pct: float
    recall_at_20pct: float
    best_f1_threshold_oof_diagnostic: float
    best_f1_oof_diagnostic: float
    true_negative_0_5: int
    false_positive_0_5: int
    false_negative_0_5: int
    true_positive_0_5: int



def patch_optbinning_sklearn_compat() -> None:
    """Patch optbinning for newer scikit-learn check_array keyword names.

    Some optbinning releases call sklearn.utils.validation.check_array with
    force_all_finite=. Newer scikit-learn versions renamed that keyword to
    ensure_all_finite=. This wrapper maps the old keyword to the new one and
    patches optbinning modules that imported check_array directly.
    """
    try:
        import sklearn.utils.validation as sklearn_validation
    except ImportError:
        return

    original_check_array = sklearn_validation.check_array
    signature = inspect.signature(original_check_array)

    if "force_all_finite" in signature.parameters:
        return

    if "ensure_all_finite" not in signature.parameters:
        return

    def compat_check_array(*args, **kwargs):
        if "force_all_finite" in kwargs and "ensure_all_finite" not in kwargs:
            kwargs["ensure_all_finite"] = kwargs.pop("force_all_finite")
        return original_check_array(*args, **kwargs)

    sklearn_validation.check_array = compat_check_array

    # optbinning imports check_array into several module namespaces. Patch any
    # already-loaded optbinning module that exposes that symbol.
    for module_name, module in list(sys.modules.items()):
        if module_name.startswith("optbinning") and hasattr(module, "check_array"):
            setattr(module, "check_array", compat_check_array)


def configure_logging(log_level: str) -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level=log_level,
        colorize=True,
        format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}",
    )


def normalize_binary_target(s: pd.Series, target_name: str) -> pd.Series:
    values = pd.to_numeric(s, errors="raise")
    if values.isna().any():
        raise ValueError(f"{target_name} contains missing values.")

    unique = set(values.unique().tolist())
    allowed = {0, 1, 0.0, 1.0, False, True}
    if not unique.issubset(allowed):
        raise ValueError(
            f"{target_name} must be binary 0/1. Found: {sorted(unique)}"
        )

    return values.astype(np.int8)


def read_feature_list(path: Path, required: bool) -> list[str]:
    if not path.exists():
        if required:
            raise FileNotFoundError(
                f"Required feature list not found: {path}. "
                "Pass --no-require-drop-candidates to continue without it."
            )
        logger.warning("Feature list not found; using empty list: {}", path)
        return []

    df = pd.read_csv(path)
    if "feature" not in df.columns:
        raise ValueError(f"{path} must contain column: feature")

    return sorted(dict.fromkeys(str(x) for x in df["feature"].dropna()))


def parse_timestamp(df: pd.DataFrame, config: RunConfig) -> pd.Series:
    if config.timestamp not in df.columns:
        raise ValueError(f"Timestamp column not found: {config.timestamp}")

    ts = pd.to_datetime(df[config.timestamp], errors="coerce")
    valid_pct = float(ts.notna().mean())
    if valid_pct < config.min_timestamp_valid_pct:
        raise ValueError(
            f"Timestamp parse valid pct too low: {valid_pct:.4f}; "
            f"required >= {config.min_timestamp_valid_pct:.4f}"
        )
    return ts


def sensor_columns(df: pd.DataFrame, config: RunConfig) -> list[str]:
    excluded = set(DROP_ALWAYS) | {config.target, config.timestamp}
    sensors = [
        col
        for col in df.columns
        if col not in excluded and col.startswith("sensor_")
    ]
    if not sensors:
        raise ValueError("No sensor_* columns found.")
    return sensors


def coerce_numeric_frame(
    df: pd.DataFrame,
    columns: Iterable[str],
    config: RunConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = list(columns)
    source = df.loc[:, cols]
    before_na = source.isna().sum(axis=0)

    converted = source.apply(pd.to_numeric, errors="coerce")
    after_na = converted.isna().sum(axis=0)

    n_rows = len(converted)
    audit = pd.DataFrame(
        {
            "feature": cols,
            "n_rows": n_rows,
            "missing_before": before_na.reindex(cols).to_numpy(dtype=int),
            "missing_after": after_na.reindex(cols).to_numpy(dtype=int),
        }
    )
    audit["new_numeric_nan"] = audit["missing_after"] - audit["missing_before"]
    audit["new_numeric_nan_pct"] = audit["new_numeric_nan"] / max(n_rows, 1)

    bad = audit[audit["new_numeric_nan_pct"] > config.max_new_numeric_nan_pct]
    if not bad.empty:
        examples = bad.sort_values("new_numeric_nan_pct", ascending=False).head(10)
        raise ValueError(
            "Numeric coercion introduced too many new NaNs. Top offenders:\n"
            f"{examples.to_string(index=False)}"
        )

    all_nan = audit[audit["missing_after"] == n_rows]
    if not all_nan.empty:
        examples = all_nan.head(10)
        raise ValueError(
            "All-NaN feature(s) after numeric coercion. Top offenders:\n"
            f"{examples.to_string(index=False)}"
        )

    return converted.copy(), audit


def build_b_drop_dead_frame(
    df: pd.DataFrame,
    config: RunConfig,
    drop_candidates: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sensors = sensor_columns(df, config)
    sensor_set = set(sensors)
    drop_set = set(drop_candidates) & sensor_set

    all_sensors, numeric_audit = coerce_numeric_frame(df, sensors, config)
    keep_cols = [col for col in sensors if col not in drop_set]
    frame = all_sensors.loc[:, keep_cols].copy()

    manifest = pd.DataFrame(
        [
            {
                "feature_set": "B_drop_dead",
                "n_input_sensors": len(sensors),
                "n_drop_candidates_loaded": len(drop_candidates),
                "n_drop_candidates_applied": len(drop_set),
                "n_features_available": len(keep_cols),
            }
        ]
    )
    return frame, manifest, numeric_audit


def sort_by_timestamp(
    df: pd.DataFrame,
    y: pd.Series,
    frame: pd.DataFrame,
    config: RunConfig,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    ts = parse_timestamp(df, config)
    order = ts.sort_values(kind="mergesort").index
    return (
        df.loc[order].reset_index(drop=True),
        y.loc[order].reset_index(drop=True),
        frame.loc[order].reset_index(drop=True),
    )


def timestamp_group_codes(ts: pd.Series) -> np.ndarray:
    parsed = pd.to_datetime(ts, errors="coerce")
    codes, _ = pd.factorize(parsed, sort=False)
    if (codes < 0).any():
        raise ValueError("Timestamp group codes contain missing timestamp rows.")
    return codes.astype(int)


def make_group_safe_time_splits(
    df: pd.DataFrame,
    y: pd.Series,
    config: RunConfig,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], pd.DataFrame]:
    ts = pd.to_datetime(df[config.timestamp], errors="coerce")
    groups = timestamp_group_codes(ts)
    n_groups = int(groups.max()) + 1
    group_indices = np.arange(n_groups)

    splitter = TimeSeriesSplit(n_splits=config.folds, gap=config.gap_groups)
    accepted: list[tuple[np.ndarray, np.ndarray]] = []
    rows: list[SplitInfo] = []

    for fold, (train_group_idx, valid_group_idx) in enumerate(
        splitter.split(group_indices),
        start=1,
    ):
        train_idx = np.flatnonzero(np.isin(groups, train_group_idx))
        valid_idx = np.flatnonzero(np.isin(groups, valid_group_idx))

        info = split_info_from_indices(
            df=df,
            y=y,
            fold=fold,
            train_idx=train_idx,
            valid_idx=valid_idx,
            gap_groups=config.gap_groups,
            train_timestamp_groups=len(train_group_idx),
            valid_timestamp_groups=len(valid_group_idx),
            config=config,
        )
        if info.skipped:
            logger.warning("Skipping fold {}: {}", fold, info.skip_reason)
        else:
            accepted.append((train_idx, valid_idx))
        rows.append(info)

    if not accepted:
        raise ValueError(
            "No time_ordered folds passed quality gates. Relax split gates."
        )

    return accepted, pd.DataFrame(asdict(row) for row in rows)


def split_info_from_indices(
    df: pd.DataFrame,
    y: pd.Series,
    fold: int,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    gap_groups: int,
    train_timestamp_groups: int,
    valid_timestamp_groups: int,
    config: RunConfig,
) -> SplitInfo:
    positives_train = int(y.iloc[train_idx].sum())
    positives_valid = int(y.iloc[valid_idx].sum())
    min_train_size = int(math.ceil(len(y) * config.min_train_size_pct))

    reasons = []
    if len(train_idx) < min_train_size:
        reasons.append(
            f"n_train={len(train_idx)} < min_train_size={min_train_size}"
        )
    if positives_train < config.min_train_positives:
        reasons.append(
            f"positives_train={positives_train} < {config.min_train_positives}"
        )
    if positives_valid < config.min_valid_positives:
        reasons.append(
            f"positives_valid={positives_valid} < {config.min_valid_positives}"
        )

    train_start, train_end = timestamp_range(df, train_idx, config)
    valid_start, valid_end = timestamp_range(df, valid_idx, config)

    return SplitInfo(
        fold=fold,
        n_train=len(train_idx),
        n_valid=len(valid_idx),
        positives_train=positives_train,
        positives_valid=positives_valid,
        train_start_timestamp=train_start,
        train_end_timestamp=train_end,
        valid_start_timestamp=valid_start,
        valid_end_timestamp=valid_end,
        train_timestamp_groups=train_timestamp_groups,
        valid_timestamp_groups=valid_timestamp_groups,
        gap_groups=gap_groups,
        skipped=bool(reasons),
        skip_reason="; ".join(reasons),
    )


def timestamp_range(
    df: pd.DataFrame,
    idx: np.ndarray,
    config: RunConfig,
) -> tuple[str, str]:
    ts = pd.to_datetime(df.iloc[idx][config.timestamp], errors="coerce")
    return str(ts.min()), str(ts.max())


def finite_or_nan(value: float) -> float:
    return float(value) if np.isfinite(value) else math.nan


def safe_roc_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return math.nan
    return finite_or_nan(roc_auc_score(y_true, proba))


def safe_average_precision(y_true: np.ndarray, proba: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return math.nan
    return finite_or_nan(average_precision_score(y_true, proba))


def recall_at_capacity(
    y_true: np.ndarray,
    proba: np.ndarray,
    capacity: float,
) -> float:
    positives = int(np.sum(y_true))
    if positives == 0:
        return math.nan

    n_alerts = max(1, int(math.ceil(len(y_true) * capacity)))
    top_idx = np.argsort(-proba, kind="mergesort")[:n_alerts]
    captured = int(np.sum(y_true[top_idx]))
    return captured / positives


def capacity_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    return {
        f"recall_at_{int(level * 100)}pct": recall_at_capacity(
            y_true,
            proba,
            level,
        )
        for level in CAPACITY_LEVELS
    }


def score_predictions(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    pred = (proba >= 0.5).astype(np.int8)
    metrics = {
        "roc_auc": safe_roc_auc(y_true, proba),
        "average_precision": safe_average_precision(y_true, proba),
        "balanced_accuracy_0_5": finite_or_nan(
            balanced_accuracy_score(y_true, pred)
        ),
    }
    metrics.update(capacity_metrics(y_true, proba))
    return metrics


def best_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y_true)) < 2:
        return math.nan, math.nan

    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    if thresholds.size == 0:
        return math.nan, math.nan

    precision = precision[:-1]
    recall = recall[:-1]
    denom = precision + recall

    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(denom > 0, 2.0 * precision * recall / denom, 0.0)

    best_idx = int(np.nanargmax(f1))
    return float(thresholds[best_idx]), float(f1[best_idx])


def rank_features(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    config: RunConfig,
) -> list[str]:
    if config.feature_rank_method == FeatureRankMethod.first:
        return list(x_train.columns)[: config.max_features]

    if config.feature_rank_method == FeatureRankMethod.variance:
        variances = x_train.var(axis=0, skipna=True).fillna(0.0)
        return list(
            variances.sort_values(ascending=False)
            .head(config.max_features)
            .index
        )

    scores = []
    y_np = y_train.to_numpy()
    for col in x_train.columns:
        s = x_train[col]
        valid = s.notna().to_numpy()
        if valid.sum() < 2 or len(np.unique(y_np[valid])) < 2:
            score = 0.0
        else:
            values = s.to_numpy()[valid]
            auc = safe_roc_auc(y_np[valid], values)
            if pd.isna(auc):
                score = 0.0
            else:
                score = abs(float(auc) - 0.5)
        scores.append((col, score))

    ranked = sorted(scores, key=lambda item: item[1], reverse=True)
    return [col for col, _ in ranked[: config.max_features]]


def make_binning_process(
    selected_features: list[str],
    config: RunConfig,
) -> BinningProcess:
    binning_fit_params = {
        "max_n_prebins": config.max_n_prebins,
        "max_n_bins": config.max_n_bins,
        "min_bin_size": config.min_bin_size,
    }
    return BinningProcess(
        variable_names=selected_features,
        max_n_prebins=config.max_n_prebins,
        min_bin_size=config.min_bin_size,
        binning_fit_params=binning_fit_params,
        n_jobs=config.binning_n_jobs,
        verbose=config.binning_verbose,
    )


def transform_woe(
    process: BinningProcess,
    x: pd.DataFrame,
) -> pd.DataFrame:
    transformed = process.transform(
        x,
        metric="woe",
        metric_special=0.0,
        metric_missing=0.0,
        show_digits=4,
    )
    if isinstance(transformed, pd.DataFrame):
        return transformed.copy()
    return pd.DataFrame(transformed, columns=x.columns, index=x.index)


def make_logistic(config: RunConfig) -> LogisticRegression:
    class_weight = "balanced" if config.class_weight_balanced else None
    return LogisticRegression(
        C=config.logistic_c,
        class_weight=class_weight,
        max_iter=config.logistic_max_iter,
        solver="liblinear",
        random_state=config.seed,
    )


def extract_feature_iv(
    process: BinningProcess,
    selected_features: list[str],
    fold: int,
) -> pd.DataFrame:
    rows = []
    for feature in selected_features:
        try:
            binned = process.get_binned_variable(feature)
            table = binned.binning_table.build()
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {
                    "fold": fold,
                    "feature": feature,
                    "iv": math.nan,
                    "js": math.nan,
                    "status": f"failed: {exc}",
                }
            )
            continue

        iv = table["IV"].sum() if "IV" in table.columns else math.nan
        js = table["JS"].sum() if "JS" in table.columns else math.nan
        rows.append(
            {
                "fold": fold,
                "feature": feature,
                "iv": float(iv) if pd.notna(iv) else math.nan,
                "js": float(js) if pd.notna(js) else math.nan,
                "status": "ok",
            }
        )
    return pd.DataFrame(rows)


def extract_top_bin_tables(
    process: BinningProcess,
    iv_df: pd.DataFrame,
    selected_features: list[str],
    fold: int,
    top_n: int = 15,
) -> pd.DataFrame:
    ok = iv_df[iv_df["status"].eq("ok")].copy()
    if ok.empty:
        return pd.DataFrame()

    top_features = (
        ok.sort_values("iv", ascending=False)
        .head(top_n)["feature"]
        .tolist()
    )

    tables = []
    for feature in top_features:
        try:
            binned = process.get_binned_variable(feature)
            table = binned.binning_table.build().copy()
        except Exception:  # noqa: BLE001
            continue

        table.insert(0, "fold", fold)
        table.insert(1, "feature", feature)
        tables.append(table)

    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True)


def build_bin_drift(
    process: BinningProcess,
    x_train: pd.DataFrame,
    x_valid: pd.DataFrame,
    selected_features: list[str],
    fold: int,
) -> pd.DataFrame:
    rows = []
    for feature in selected_features:
        try:
            train_bins = process.transform(
                x_train[[feature]],
                metric="bins",
                show_digits=4,
            )
            valid_bins = process.transform(
                x_valid[[feature]],
                metric="bins",
                show_digits=4,
            )
        except Exception:  # noqa: BLE001
            continue

        train_s = pd.Series(np.asarray(train_bins).ravel(), name="bin")
        valid_s = pd.Series(np.asarray(valid_bins).ravel(), name="bin")

        train_dist = train_s.value_counts(normalize=True, dropna=False)
        valid_dist = valid_s.value_counts(normalize=True, dropna=False)
        all_bins = sorted(set(train_dist.index).union(set(valid_dist.index)), key=str)

        for bin_label in all_bins:
            p_train = float(train_dist.get(bin_label, 0.0))
            p_valid = float(valid_dist.get(bin_label, 0.0))
            rows.append(
                {
                    "fold": fold,
                    "feature": feature,
                    "bin": str(bin_label),
                    "train_pct": p_train,
                    "valid_pct": p_valid,
                    "abs_delta_pct": abs(p_valid - p_train),
                    "signed_delta_pct": p_valid - p_train,
                }
            )

    return pd.DataFrame(rows)


def run_fold(
    fold: int,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    x: pd.DataFrame,
    y: pd.Series,
    base_df: pd.DataFrame,
    config: RunConfig,
) -> tuple[np.ndarray, FoldMetric, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x_train_full = x.iloc[train_idx]
    x_valid_full = x.iloc[valid_idx]
    y_train = y.iloc[train_idx]
    y_valid = y.iloc[valid_idx]

    selected = rank_features(x_train_full, y_train, config)
    x_train = x_train_full.loc[:, selected]
    x_valid = x_valid_full.loc[:, selected]

    process = make_binning_process(selected, config)
    process.fit(x_train, y_train)

    x_train_woe = transform_woe(process, x_train)
    x_valid_woe = transform_woe(process, x_valid)

    model = make_logistic(config)
    model.fit(x_train_woe, y_train)

    proba = model.predict_proba(x_valid_woe)[:, 1]
    metrics = score_predictions(y_valid.to_numpy(), proba)
    start_ts, end_ts = timestamp_range(base_df, valid_idx, config)

    fold_metric = FoldMetric(
        fold=fold,
        n_train=len(train_idx),
        n_valid=len(valid_idx),
        positives_train=int(y_train.sum()),
        positives_valid=int(y_valid.sum()),
        n_features_selected=len(selected),
        valid_start_timestamp=start_ts,
        valid_end_timestamp=end_ts,
        roc_auc=metrics["roc_auc"],
        average_precision=metrics["average_precision"],
        balanced_accuracy_0_5=metrics["balanced_accuracy_0_5"],
        recall_at_1pct=metrics["recall_at_1pct"],
        recall_at_2pct=metrics["recall_at_2pct"],
        recall_at_5pct=metrics["recall_at_5pct"],
        recall_at_10pct=metrics["recall_at_10pct"],
        recall_at_15pct=metrics["recall_at_15pct"],
        recall_at_20pct=metrics["recall_at_20pct"],
    )

    feature_manifest = pd.DataFrame(
        {
            "fold": fold,
            "feature": selected,
            "rank": np.arange(1, len(selected) + 1),
            "rank_method": config.feature_rank_method.value,
        }
    )

    iv_df = extract_feature_iv(process, selected, fold)
    bin_tables = extract_top_bin_tables(process, iv_df, selected, fold)
    bin_drift = build_bin_drift(process, x_train, x_valid, selected, fold)

    return proba, fold_metric, feature_manifest, iv_df, bin_tables, bin_drift


def summary_from_oof(
    y: pd.Series,
    oof: np.ndarray,
    fold_metrics: list[FoldMetric],
) -> SummaryMetric:
    valid_mask = ~np.isnan(oof)
    y_eval = y.to_numpy()[valid_mask]
    oof_eval = oof[valid_mask]
    pred_eval = (oof_eval >= 0.5).astype(np.int8)

    metrics = score_predictions(y_eval, oof_eval)
    threshold, best_f1 = best_f1_threshold(y_eval, oof_eval)
    tn, fp, fn, tp = confusion_matrix(y_eval, pred_eval, labels=[0, 1]).ravel()

    return SummaryMetric(
        candidate="optbinning_woe_logistic_timecv",
        n_rows_scored=int(valid_mask.sum()),
        n_warmup_rows_unscored=int((~valid_mask).sum()),
        positives_scored=int(y_eval.sum()),
        positive_rate_scored=float(np.mean(y_eval)),
        mean_features_selected=float(
            np.mean([row.n_features_selected for row in fold_metrics])
        ),
        roc_auc=metrics["roc_auc"],
        average_precision=metrics["average_precision"],
        balanced_accuracy_0_5=metrics["balanced_accuracy_0_5"],
        recall_at_1pct=metrics["recall_at_1pct"],
        recall_at_2pct=metrics["recall_at_2pct"],
        recall_at_5pct=metrics["recall_at_5pct"],
        recall_at_10pct=metrics["recall_at_10pct"],
        recall_at_15pct=metrics["recall_at_15pct"],
        recall_at_20pct=metrics["recall_at_20pct"],
        best_f1_threshold_oof_diagnostic=threshold,
        best_f1_oof_diagnostic=best_f1,
        true_negative_0_5=int(tn),
        false_positive_0_5=int(fp),
        false_negative_0_5=int(fn),
        true_positive_0_5=int(tp),
    )


def build_oof_predictions(
    y: pd.Series,
    oof: np.ndarray,
    base_df: pd.DataFrame,
    config: RunConfig,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_index_sorted": np.arange(len(y)),
            "target": y.to_numpy(),
            "oof_proba": oof,
            "has_oof": ~np.isnan(oof),
            config.timestamp: base_df[config.timestamp].to_numpy(),
            "candidate": "optbinning_woe_logistic_timecv",
        }
    )


def write_outputs(
    config: RunConfig,
    summary_df: pd.DataFrame,
    fold_metrics_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    bin_tables_df: pd.DataFrame,
    iv_df: pd.DataFrame,
    bin_drift_df: pd.DataFrame,
    feature_manifest_df: pd.DataFrame,
    numeric_audit_df: pd.DataFrame,
    split_quality_df: pd.DataFrame,
) -> None:
    config.out_dir.mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(config.out_dir / "optbinning_oof_summary.csv", index=False)
    fold_metrics_df.to_csv(config.out_dir / "optbinning_fold_metrics.csv", index=False)
    oof_df.to_csv(config.out_dir / "optbinning_oof_predictions.csv", index=False)
    bin_tables_df.to_csv(
        config.out_dir / "optbinning_bin_tables_top_features.csv",
        index=False,
    )
    iv_df.to_csv(config.out_dir / "optbinning_feature_iv_by_fold.csv", index=False)
    bin_drift_df.to_csv(config.out_dir / "optbinning_bin_drift_by_fold.csv", index=False)
    feature_manifest_df.to_csv(
        config.out_dir / "optbinning_feature_manifest.csv",
        index=False,
    )
    numeric_audit_df.to_csv(
        config.out_dir / "optbinning_numeric_coercion_audit.csv",
        index=False,
    )
    split_quality_df.to_csv(config.out_dir / "optbinning_split_quality.csv", index=False)

    manifest = config.model_dump(mode="json")
    manifest["binning_scope"] = "fold_local_supervised"
    manifest["drop_candidates_scope"] = "global_unsupervised_full_dataset"
    manifest["validation_note"] = (
        "OptBinning is fit only on training folds. Validation folds are transformed "
        "with the fold-local fitted binning process."
    )
    (config.out_dir / "optbinning_run_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )


def print_summary_table(summary_df: pd.DataFrame) -> None:
    table = Table(title="OptBinning WOE logistic OOF summary")
    cols = [
        "candidate",
        "roc_auc",
        "average_precision",
        "balanced_accuracy_0_5",
        "recall_at_5pct",
        "recall_at_10pct",
        "recall_at_20pct",
        "mean_features_selected",
    ]
    for col in cols:
        justify = "left" if col == "candidate" else "right"
        table.add_column(col, justify=justify)

    for _, row in summary_df.iterrows():
        table.add_row(
            str(row["candidate"]),
            fmt_float(row["roc_auc"]),
            fmt_float(row["average_precision"]),
            fmt_float(row["balanced_accuracy_0_5"]),
            fmt_float(row["recall_at_5pct"]),
            fmt_float(row["recall_at_10pct"]),
            fmt_float(row["recall_at_20pct"]),
            fmt_float(row["mean_features_selected"]),
        )
    CONSOLE.print(table)


def print_best_practices_table() -> None:
    table = Table(title="Best-practices readout", show_lines=True)
    table.add_column("Check", style="bold")
    table.add_column("Why it matters")
    table.add_column("Action")

    rows = [
        (
            "Fold-local binning",
            "Supervised binning leaks if fit globally.",
            "Fit only on train fold.",
        ),
        (
            "Scorecard challenger",
            "WOE logistic is interpretable but may underfit.",
            "Compare to B_bag3 externally.",
        ),
        (
            "Bin drift",
            "Random-vs-time gap may come from sensor distribution shift.",
            "Inspect optbinning_bin_drift_by_fold.csv.",
        ),
        (
            "Tiny positive count",
            "Bins can overfit rare failures.",
            "Keep max bins small and inspect event counts.",
        ),
    ]
    for row in rows:
        table.add_row(*row)
    CONSOLE.print(table)


def fmt_float(value: float) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.6f}"


def run_pipeline(config: RunConfig) -> None:
    patch_optbinning_sklearn_compat()
    config = config.effective()
    configure_logging(config.log_level)

    logger.info("Loading input: {}", config.input_path)
    df = pd.read_csv(config.input_path)

    if config.target not in df.columns:
        raise ValueError(f"Target column not found: {config.target}")
    if config.timestamp not in df.columns:
        raise ValueError(f"Timestamp column not found: {config.timestamp}")

    y = normalize_binary_target(df[config.target], config.target)
    logger.info(
        "Rows: {} | positives: {} | fail rate: {:.6f}",
        len(y),
        int(y.sum()),
        float(y.mean()),
    )

    drop_candidates = read_feature_list(
        config.drop_candidates_path,
        required=config.require_drop_candidates,
    )
    logger.info("Drop candidates loaded: {}", len(drop_candidates))

    frame, base_manifest, numeric_audit = build_b_drop_dead_frame(
        df=df,
        config=config,
        drop_candidates=drop_candidates,
    )
    sorted_df, sorted_y, sorted_frame = sort_by_timestamp(df, y, frame, config)
    splits, split_quality = make_group_safe_time_splits(sorted_df, sorted_y, config)

    oof = np.full(len(sorted_y), np.nan, dtype=float)
    fold_metrics: list[FoldMetric] = []
    feature_manifest_parts = [base_manifest]
    iv_parts = []
    bin_table_parts = []
    bin_drift_parts = []

    for fold, (train_idx, valid_idx) in tqdm(
        list(enumerate(splits, start=1)),
        desc="optbinning folds",
    ):
        proba, fold_metric, feature_manifest, iv_df, bin_tables, bin_drift = run_fold(
            fold=fold,
            train_idx=train_idx,
            valid_idx=valid_idx,
            x=sorted_frame,
            y=sorted_y,
            base_df=sorted_df,
            config=config,
        )
        oof[valid_idx] = proba
        fold_metrics.append(fold_metric)
        feature_manifest_parts.append(feature_manifest)
        iv_parts.append(iv_df)
        if not bin_tables.empty:
            bin_table_parts.append(bin_tables)
        if not bin_drift.empty:
            bin_drift_parts.append(bin_drift)

    summary = summary_from_oof(sorted_y, oof, fold_metrics)
    summary_df = pd.DataFrame([asdict(summary)])
    fold_metrics_df = pd.DataFrame(asdict(row) for row in fold_metrics)
    oof_df = build_oof_predictions(sorted_y, oof, sorted_df, config)
    feature_manifest_df = pd.concat(feature_manifest_parts, ignore_index=True)
    iv_df = pd.concat(iv_parts, ignore_index=True) if iv_parts else pd.DataFrame()
    bin_tables_df = (
        pd.concat(bin_table_parts, ignore_index=True)
        if bin_table_parts
        else pd.DataFrame()
    )
    bin_drift_df = (
        pd.concat(bin_drift_parts, ignore_index=True)
        if bin_drift_parts
        else pd.DataFrame()
    )

    write_outputs(
        config=config,
        summary_df=summary_df,
        fold_metrics_df=fold_metrics_df,
        oof_df=oof_df,
        bin_tables_df=bin_tables_df,
        iv_df=iv_df,
        bin_drift_df=bin_drift_df,
        feature_manifest_df=feature_manifest_df,
        numeric_audit_df=numeric_audit,
        split_quality_df=split_quality,
    )

    print_summary_table(summary_df)
    print_best_practices_table()
    logger.success("Wrote outputs to {}", config.out_dir)
    logger.info("Readout: compare scorecard OOF externally to B_bag3.")


@APP.command()
def run(
    input_path: Annotated[
        Path,
        typer.Option("--input", help="Input combined CSV."),
    ] = DEFAULT_INPUT,
    drop_candidates_path: Annotated[
        Path,
        typer.Option("--drop-candidates", help="Near-constant drop candidates CSV."),
    ] = DEFAULT_DROP_CANDIDATES,
    out_dir: Annotated[
        Path,
        typer.Option("--out-dir", help="Output directory."),
    ] = DEFAULT_OUT_DIR,
    target: Annotated[str, typer.Option("--target")] = TARGET_COL,
    timestamp: Annotated[str, typer.Option("--timestamp")] = TIMESTAMP_COL,
    folds: Annotated[int, typer.Option("--folds", min=2)] = 5,
    seed: Annotated[int, typer.Option("--seed")] = SEED,
    gap_groups: Annotated[int, typer.Option("--gap-groups", min=0)] = 1,
    min_train_positives: Annotated[
        int,
        typer.Option("--min-train-positives", min=0),
    ] = 20,
    min_valid_positives: Annotated[
        int,
        typer.Option("--min-valid-positives", min=0),
    ] = 5,
    min_train_size_pct: Annotated[
        float,
        typer.Option("--min-train-size-pct", min=0.0, max=0.99),
    ] = 0.0,
    min_timestamp_valid_pct: Annotated[
        float,
        typer.Option("--min-timestamp-valid-pct", min=0.01, max=1.0),
    ] = 0.95,
    max_new_numeric_nan_pct: Annotated[
        float,
        typer.Option("--max-new-numeric-nan-pct", min=0.0, max=1.0),
    ] = 0.001,
    require_drop_candidates: Annotated[
        bool,
        typer.Option(
            "--require-drop-candidates/--no-require-drop-candidates",
            help="Fail if drop-candidates file is missing.",
        ),
    ] = True,
    max_features: Annotated[
        int,
        typer.Option("--max-features", min=1),
    ] = 50,
    feature_rank_method: Annotated[
        FeatureRankMethod,
        typer.Option("--feature-rank-method"),
    ] = FeatureRankMethod.univariate_auc,
    max_n_prebins: Annotated[int, typer.Option("--max-n-prebins", min=2)] = 20,
    max_n_bins: Annotated[int, typer.Option("--max-n-bins", min=2)] = 6,
    min_bin_size: Annotated[
        float,
        typer.Option("--min-bin-size", min=0.0, max=0.5),
    ] = 0.03,
    binning_n_jobs: Annotated[int, typer.Option("--binning-n-jobs")] = 1,
    binning_verbose: Annotated[bool, typer.Option("--binning-verbose")] = False,
    logistic_c: Annotated[float, typer.Option("--logistic-c", min=0.0001)] = 0.5,
    logistic_max_iter: Annotated[
        int,
        typer.Option("--logistic-max-iter", min=100),
    ] = 1000,
    class_weight_balanced: Annotated[
        bool,
        typer.Option("--class-weight-balanced/--no-class-weight-balanced"),
    ] = True,
    fast: Annotated[bool, typer.Option("--fast")] = False,
    log_level: Annotated[str, typer.Option("--log-level")] = "INFO",
) -> None:
    """Run fold-local OptBinning WOE logistic scorecard audit."""
    config = RunConfig(
        input_path=input_path,
        drop_candidates_path=drop_candidates_path,
        out_dir=out_dir,
        target=target,
        timestamp=timestamp,
        folds=folds,
        seed=seed,
        gap_groups=gap_groups,
        min_train_positives=min_train_positives,
        min_valid_positives=min_valid_positives,
        min_train_size_pct=min_train_size_pct,
        min_timestamp_valid_pct=min_timestamp_valid_pct,
        max_new_numeric_nan_pct=max_new_numeric_nan_pct,
        require_drop_candidates=require_drop_candidates,
        max_features=max_features,
        feature_rank_method=feature_rank_method,
        max_n_prebins=max_n_prebins,
        max_n_bins=max_n_bins,
        min_bin_size=min_bin_size,
        binning_n_jobs=binning_n_jobs,
        binning_verbose=binning_verbose,
        logistic_c=logistic_c,
        logistic_max_iter=logistic_max_iter,
        class_weight_balanced=class_weight_balanced,
        fast=fast,
        log_level=log_level,
    )
    run_pipeline(config)


@APP.command()
def doctor() -> None:
    """Check package imports and OptBinning/scikit-learn compatibility."""
    patch_optbinning_sklearn_compat()
    imports = {
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    try:
        import sklearn

        imports["scikit-learn"] = sklearn.__version__
    except ImportError:
        imports["scikit-learn"] = "missing"

    try:
        import sklearn

        imports["scikit-learn"] = sklearn.__version__
    except ImportError:
        imports["scikit-learn"] = "missing"

    try:
        import pydantic

        imports["pydantic"] = pydantic.__version__
    except ImportError:
        imports["pydantic"] = "missing"

    try:
        imports["optbinning"] = optbinning.__version__
        imports["optbinning_sklearn_compat_patch"] = "enabled"
    except Exception:
        imports["optbinning"] = "missing"

    table = Table(title="Environment doctor")
    table.add_column("Package")
    table.add_column("Version", justify="right")
    for package, version in imports.items():
        table.add_row(package, str(version))
    CONSOLE.print(table)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        APP()
