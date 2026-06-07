#!/usr/bin/env python3
"""
SECOM XGBoost seed-bagging + simple blend runner v2.

Modeling stance
---------------
Keep:
    - B/G/F XGBoost seed bagging
    - fixed simple blends
Reject for now:
    - stacking
    - PyTorch GRU without true sequence keys

v2 guardrails
-------------
Adds implementation hardening requested after outside audits:

    - group-safe timestamp splits
    - optional gap between train and validation timestamp groups
    - split quality gates
    - numeric coercion audit
    - validated + normalized blend weights
    - single shared blend_oof helper
    - clean explicit candidate naming
    - CPU oversubscription guard
    - manifest note for global unsupervised drop-candidate scope

Inputs
------
Default files in current directory:
    secom_combined.csv
    near_constant_drop_candidates.csv

Outputs
-------
    xgb_bag_blend_summary.csv
    xgb_bag_blend_folds.csv
    xgb_bag_blend_oof_predictions.csv
    xgb_bag_blend_capacity_curve.csv
    xgb_bag_blend_delta_vs_B_bag.csv
    xgb_bag_blend_feature_manifest.csv
    xgb_bag_blend_numeric_coercion_audit.csv
    xgb_bag_blend_split_quality.csv
    xgb_bag_blend_run_manifest.json

Examples
--------
Doctor:
    python xgb_oof_bag_blend_runner_v2.py doctor

Fast primary run:
    python xgb_oof_bag_blend_runner_v2.py run --fast

Fast with random-CV sanity:
    python xgb_oof_bag_blend_runner_v2.py run --fast --include-random-cv

Bag3 CPU-balanced:
    python xgb_oof_bag_blend_runner_v2.py run \
        --fast \
        --include-random-cv \
        --bag-seeds 3 \
        --parallel-feature-sets 1 \
        --n-jobs-xgb 8

Group-gap run:
    python xgb_oof_bag_blend_runner_v2.py run \
        --fast \
        --gap-groups 1 \
        --min-train-positives 20 \
        --min-valid-positives 5
"""

from __future__ import annotations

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
from joblib import Parallel, delayed
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator
from rich.console import Console
from rich.table import Table
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from tqdm.auto import tqdm

try:
    from xgboost import XGBClassifier
except ImportError as exc:  # pragma: no cover
    raise SystemExit("xgboost missing. Install with: pip install xgboost") from exc


APP = typer.Typer(
    add_completion=False,
    help="Run SECOM XGBoost seed-bagging and simple blend experiments.",
)
CONSOLE = Console()

SEED = 314159
TARGET_COL = "target_fail"
TIMESTAMP_COL = "timestamp"

DEFAULT_INPUT = Path("secom_combined.csv")
DEFAULT_DROP_CANDIDATES = Path("near_constant_drop_candidates.csv")
DEFAULT_OUT_DIR = Path("xgb_bag_blend_results_v2")

DROP_ALWAYS = {"sample_id", "label_raw", TARGET_COL, TIMESTAMP_COL}
CAPACITY_LEVELS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20)
BLEND_WEIGHT_TOLERANCE = 1e-9


class TreeMethod(str, Enum):
    auto = "auto"
    hist = "hist"
    approx = "approx"
    exact = "exact"


class CvMode(str, Enum):
    time_ordered = "time_ordered"
    random_stratified = "random_stratified"


class FeatureSetName(str, Enum):
    b_drop_dead = "B_drop_dead"
    g_b_dow_tree = "G_B_dow_tree"
    f_b_dow_cyclic = "F_B_dow_cyclic"


FEATURE_TO_BAG_PREFIX = {
    FeatureSetName.b_drop_dead.value: "B",
    FeatureSetName.g_b_dow_tree.value: "G",
    FeatureSetName.f_b_dow_cyclic.value: "F",
}


class RunConfig(BaseModel):
    """Validated runtime config."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    input_path: Path = DEFAULT_INPUT
    drop_candidates_path: Path = DEFAULT_DROP_CANDIDATES
    out_dir: Path = DEFAULT_OUT_DIR

    target: str = TARGET_COL
    timestamp: str = TIMESTAMP_COL
    folds: int = Field(default=5, ge=2)
    include_random_cv: bool = False
    seed: int = SEED
    bag_seeds: int = Field(default=3, ge=1, le=25)

    # Time split hardening.
    gap_groups: int = Field(default=0, ge=0)
    min_train_positives: int = Field(default=1, ge=0)
    min_valid_positives: int = Field(default=1, ge=0)
    min_train_size_pct: float = Field(default=0.0, ge=0.0, lt=1.0)

    # Data quality gates.
    min_timestamp_valid_pct: float = Field(default=0.95, gt=0.0, le=1.0)
    max_new_numeric_nan_pct: float = Field(default=0.001, ge=0.0, le=1.0)
    require_drop_candidates: bool = True

    # CPU safety.
    allow_oversubscription: bool = False

    # XGBoost.
    n_estimators: int = Field(default=800, ge=1)
    learning_rate: float = Field(default=0.03, gt=0.0)
    max_depth: int = Field(default=3, ge=1)
    min_child_weight: float = Field(default=10.0, ge=0.0)
    subsample: float = Field(default=0.85, gt=0.0, le=1.0)
    colsample_bytree: float = Field(default=0.75, gt=0.0, le=1.0)
    reg_lambda: float = Field(default=8.0, ge=0.0)
    reg_alpha: float = Field(default=1.0, ge=0.0)
    gamma: float = Field(default=1.0, ge=0.0)
    tree_method: TreeMethod = TreeMethod.hist
    n_jobs_xgb: int = -1
    parallel_feature_sets: int = Field(default=1, ge=1)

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
        """Apply fast-mode overrides after validation."""
        if not self.fast:
            return self

        return self.model_copy(
            update={
                "n_estimators": min(self.n_estimators, 300),
                "max_depth": min(self.max_depth, 3),
                "learning_rate": max(self.learning_rate, 0.04),
            }
        )


@dataclass(frozen=True)
class SplitInfo:
    cv_mode: str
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
class FoldResult:
    candidate: str
    base_feature_set: str
    cv_mode: str
    fold: int
    seed_count: int
    n_train: int
    n_valid: int
    positives_train: int
    positives_valid: int
    valid_start_timestamp: str
    valid_end_timestamp: str
    n_features: int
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
class SummaryResult:
    candidate: str
    base_feature_set: str
    candidate_type: str
    cv_mode: str
    seed_count: int
    n_rows_scored: int
    n_warmup_rows_unscored: int
    n_features: int
    positives_scored: int
    positive_rate_scored: float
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


@dataclass(frozen=True)
class BagJobResult:
    candidate: str
    base_feature_set: str
    oof: pd.DataFrame
    folds: list[FoldResult]
    summary: SummaryResult


@dataclass(frozen=True)
class BlendOutput:
    proba: np.ndarray
    valid_mask: np.ndarray
    weights: dict[str, float]


def configure_logging(log_level: str) -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        level=log_level,
        colorize=True,
        format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}",
    )


def validate_cpu_plan(config: RunConfig) -> None:
    if (
        config.parallel_feature_sets > 1
        and config.n_jobs_xgb == -1
        and not config.allow_oversubscription
    ):
        raise ValueError(
            "CPU oversubscription risk: --parallel-feature-sets > 1 with "
            "--n-jobs-xgb -1 lets every process use all cores. Use "
            "--n-jobs-xgb N or pass --allow-oversubscription."
        )

    cpu_count = os.cpu_count() or 1
    if config.n_jobs_xgb > 0:
        requested_threads = config.parallel_feature_sets * config.n_jobs_xgb
        if requested_threads > cpu_count and not config.allow_oversubscription:
            raise ValueError(
                f"CPU oversubscription risk: requested roughly "
                f"{requested_threads} threads on {cpu_count} cores. Lower "
                "--parallel-feature-sets or --n-jobs-xgb, or pass "
                "--allow-oversubscription."
            )


def normalize_binary_target(s: pd.Series, target_name: str) -> pd.Series:
    values = pd.to_numeric(s, errors="raise")
    if values.isna().any():
        raise ValueError(f"{target_name} contains missing values.")

    unique = set(values.unique().tolist())
    allowed = {0, 1, 0.0, 1.0, False, True}
    if not unique.issubset(allowed):
        raise ValueError(f"{target_name} must be binary 0/1. Found: {sorted(unique)}")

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


def sensor_columns(df: pd.DataFrame, target: str, timestamp: str) -> list[str]:
    excluded = set(DROP_ALWAYS) | {target, timestamp}
    sensors = [
        col for col in df.columns if col not in excluded and col.startswith("sensor_")
    ]
    if not sensors:
        raise ValueError("No sensor_* columns found.")
    return sensors


def parse_timestamp(df: pd.DataFrame, timestamp: str, config: RunConfig) -> pd.Series:
    if timestamp not in df.columns:
        raise ValueError(f"Timestamp column not found: {timestamp}")

    ts = pd.to_datetime(df[timestamp], errors="coerce")
    valid_pct = float(ts.notna().mean())
    if valid_pct < config.min_timestamp_valid_pct:
        raise ValueError(
            f"Timestamp parse valid pct too low: {valid_pct:.4f}; "
            f"required >= {config.min_timestamp_valid_pct:.4f}"
        )

    return ts


def coerce_numeric_frame(
    df: pd.DataFrame,
    columns: Iterable[str],
    config: RunConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coerce selected columns to numeric and audit new NaN injection."""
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


def build_calendar_features(
    df: pd.DataFrame,
    timestamp: str,
    config: RunConfig,
) -> pd.DataFrame:
    ts = parse_timestamp(df, timestamp, config)
    dow = ts.dt.dayofweek
    angle = 2.0 * np.pi * dow.astype(float) / 7.0

    return pd.DataFrame(
        {
            "day_of_week": dow.fillna(-1).astype(np.int8),
            "is_weekend": dow.isin([5, 6]).fillna(False).astype(np.int8),
            "dow_sin": np.sin(angle),
            "dow_cos": np.cos(angle),
        },
        index=df.index,
    ).copy()


def build_candidate_feature_sets(
    df: pd.DataFrame,
    config: RunConfig,
    drop_candidates: list[str],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    sensors = sensor_columns(df, target=config.target, timestamp=config.timestamp)
    sensor_set = set(sensors)
    drop_set = set(drop_candidates) & sensor_set

    all_sensor_values, numeric_audit = coerce_numeric_frame(df, sensors, config)

    b_cols = [col for col in sensors if col not in drop_set]
    b_drop_dead = all_sensor_values.loc[:, b_cols].copy()

    calendar = build_calendar_features(df, config.timestamp, config)
    g_tree = pd.concat(
        [b_drop_dead, calendar.loc[:, ["day_of_week", "is_weekend"]]],
        axis=1,
    ).copy()
    f_cyclic = pd.concat(
        [b_drop_dead, calendar.loc[:, ["dow_sin", "dow_cos"]]],
        axis=1,
    ).copy()

    feature_sets = {
        FeatureSetName.b_drop_dead.value: b_drop_dead,
        FeatureSetName.g_b_dow_tree.value: g_tree,
        FeatureSetName.f_b_dow_cyclic.value: f_cyclic,
    }

    manifest = build_feature_manifest(feature_sets)
    return feature_sets, manifest, numeric_audit


def build_feature_manifest(feature_sets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, frame in feature_sets.items():
        rows.append(
            {
                "feature_set": name,
                "n_features": frame.shape[1],
                "n_original_sensors": sum(
                    col.startswith("sensor_") for col in frame.columns
                ),
                "n_calendar_features": sum(
                    col in {"day_of_week", "is_weekend", "dow_sin", "dow_cos"}
                    for col in frame.columns
                ),
                "has_day_of_week": "day_of_week" in frame.columns,
                "has_is_weekend": "is_weekend" in frame.columns,
                "has_dow_sin_cos": {"dow_sin", "dow_cos"}.issubset(frame.columns),
            }
        )
    return pd.DataFrame(rows)


def sort_by_timestamp(
    df: pd.DataFrame,
    y: pd.Series,
    feature_sets: dict[str, pd.DataFrame],
    config: RunConfig,
) -> tuple[pd.DataFrame, pd.Series, dict[str, pd.DataFrame]]:
    ts = parse_timestamp(df, config.timestamp, config)
    order = ts.sort_values(kind="mergesort").index

    sorted_df = df.loc[order].reset_index(drop=True)
    sorted_y = y.loc[order].reset_index(drop=True)
    sorted_sets = {
        name: frame.loc[order].reset_index(drop=True)
        for name, frame in feature_sets.items()
    }

    return sorted_df, sorted_y, sorted_sets


def timestamp_group_codes(ts: pd.Series) -> np.ndarray:
    parsed = pd.to_datetime(ts, errors="coerce")
    # Data are already sorted by timestamp. sort=False preserves encounter order.
    codes, _ = pd.factorize(parsed, sort=False)
    if (codes < 0).any():
        raise ValueError("Timestamp group codes contain missing timestamp rows.")
    return codes.astype(int)


def make_group_safe_time_splits(
    df: pd.DataFrame,
    y: pd.Series,
    config: RunConfig,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], pd.DataFrame]:
    """Build TimeSeriesSplit over timestamp groups, not individual rows."""
    ts = pd.to_datetime(df[config.timestamp], errors="coerce")
    groups = timestamp_group_codes(ts)
    n_groups = int(groups.max()) + 1
    group_indices = np.arange(n_groups)

    splitter = TimeSeriesSplit(
        n_splits=config.folds,
        gap=config.gap_groups,
    )

    accepted: list[tuple[np.ndarray, np.ndarray]] = []
    quality_rows: list[SplitInfo] = []

    for fold, (train_group_idx, valid_group_idx) in enumerate(
        splitter.split(group_indices),
        start=1,
    ):
        train_mask = np.isin(groups, train_group_idx)
        valid_mask = np.isin(groups, valid_group_idx)

        train_idx = np.flatnonzero(train_mask)
        valid_idx = np.flatnonzero(valid_mask)

        info = split_info_from_indices(
            df=df,
            y=y,
            cv_mode=CvMode.time_ordered,
            fold=fold,
            train_idx=train_idx,
            valid_idx=valid_idx,
            gap_groups=config.gap_groups,
            train_timestamp_groups=len(train_group_idx),
            valid_timestamp_groups=len(valid_group_idx),
            config=config,
        )

        if info.skipped:
            logger.warning(
                "Skipping time fold {}: {}",
                fold,
                info.skip_reason,
            )
        else:
            accepted.append((train_idx, valid_idx))

        quality_rows.append(info)

    if not accepted:
        raise ValueError(
            "No time_ordered folds passed quality gates. Relax "
            "--min-train-positives, --min-valid-positives, or folds/gap settings."
        )

    return accepted, pd.DataFrame(asdict(row) for row in quality_rows)


def make_random_splits(
    df: pd.DataFrame,
    y: pd.Series,
    config: RunConfig,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], pd.DataFrame]:
    splitter = StratifiedKFold(
        n_splits=config.folds,
        shuffle=True,
        random_state=config.seed,
    )
    indices = np.arange(len(y))

    accepted: list[tuple[np.ndarray, np.ndarray]] = []
    quality_rows: list[SplitInfo] = []

    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(indices, y.to_numpy()),
        start=1,
    ):
        info = split_info_from_indices(
            df=df,
            y=y,
            cv_mode=CvMode.random_stratified,
            fold=fold,
            train_idx=train_idx,
            valid_idx=valid_idx,
            gap_groups=0,
            train_timestamp_groups=count_timestamp_groups(df, train_idx, config),
            valid_timestamp_groups=count_timestamp_groups(df, valid_idx, config),
            config=config,
        )

        if info.skipped:
            logger.warning("Skipping random fold {}: {}", fold, info.skip_reason)
        else:
            accepted.append((train_idx, valid_idx))

        quality_rows.append(info)

    if not accepted:
        raise ValueError("No random_stratified folds passed quality gates.")

    return accepted, pd.DataFrame(asdict(row) for row in quality_rows)


def count_timestamp_groups(
    df: pd.DataFrame,
    idx: np.ndarray,
    config: RunConfig,
) -> int:
    return int(
        pd.to_datetime(df.iloc[idx][config.timestamp], errors="coerce").nunique()
    )


def split_info_from_indices(
    df: pd.DataFrame,
    y: pd.Series,
    cv_mode: CvMode,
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

    skip_reasons = []
    if len(train_idx) < min_train_size:
        skip_reasons.append(
            f"n_train={len(train_idx)} < min_train_size={min_train_size}"
        )
    if positives_train < config.min_train_positives:
        skip_reasons.append(
            f"positives_train={positives_train} < {config.min_train_positives}"
        )
    if positives_valid < config.min_valid_positives:
        skip_reasons.append(
            f"positives_valid={positives_valid} < {config.min_valid_positives}"
        )

    train_start, train_end = timestamp_range(df, train_idx, config)
    valid_start, valid_end = timestamp_range(df, valid_idx, config)

    return SplitInfo(
        cv_mode=cv_mode.value,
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
        skipped=bool(skip_reasons),
        skip_reason="; ".join(skip_reasons),
    )


def timestamp_range(
    df: pd.DataFrame,
    idx: np.ndarray,
    config: RunConfig,
) -> tuple[str, str]:
    ts = pd.to_datetime(df.iloc[idx][config.timestamp], errors="coerce")
    return str(ts.min()), str(ts.max())


def make_seed_list(seed: int, bag_seeds: int) -> list[int]:
    rng = np.random.default_rng(seed)
    generated = rng.integers(1, np.iinfo(np.int32).max, size=bag_seeds)
    return [int(x) for x in generated]


def candidate_name_for_feature_set(feature_set_name: str, seed_count: int) -> str:
    if feature_set_name not in FEATURE_TO_BAG_PREFIX:
        raise ValueError(f"Unknown feature set for bag candidate: {feature_set_name}")
    return f"{FEATURE_TO_BAG_PREFIX[feature_set_name]}_bag{seed_count}"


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


def make_model(
    y_train: pd.Series,
    config: RunConfig,
    model_seed: int,
) -> XGBClassifier:
    positives = int(y_train.sum())
    negatives = int(len(y_train) - positives)
    scale_pos_weight = negatives / positives if positives else 1.0

    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=config.n_estimators,
        learning_rate=config.learning_rate,
        max_depth=config.max_depth,
        min_child_weight=config.min_child_weight,
        subsample=config.subsample,
        colsample_bytree=config.colsample_bytree,
        reg_lambda=config.reg_lambda,
        reg_alpha=config.reg_alpha,
        gamma=config.gamma,
        scale_pos_weight=scale_pos_weight,
        tree_method=config.tree_method.value,
        random_state=model_seed,
        n_jobs=config.n_jobs_xgb,
        verbosity=0,
    )


def score_predictions(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    pred = (proba >= 0.5).astype(np.int8)
    metrics = {
        "roc_auc": safe_roc_auc(y_true, proba),
        "average_precision": safe_average_precision(y_true, proba),
        "balanced_accuracy_0_5": finite_or_nan(balanced_accuracy_score(y_true, pred)),
    }
    metrics.update(capacity_metrics(y_true, proba))
    return metrics


def validate_metric_ranges(summary_df: pd.DataFrame) -> None:
    metric_cols = [
        "roc_auc",
        "average_precision",
        "balanced_accuracy_0_5",
        "recall_at_1pct",
        "recall_at_2pct",
        "recall_at_5pct",
        "recall_at_10pct",
        "recall_at_15pct",
        "recall_at_20pct",
    ]
    for col in metric_cols:
        values = summary_df[col].dropna()
        bad = values[(values < 0.0) | (values > 1.0)]
        if not bad.empty:
            raise ValueError(f"Metric {col} has values outside [0, 1].")


def summary_from_oof(
    candidate: str,
    base_feature_set: str,
    candidate_type: str,
    cv_mode: CvMode,
    seed_count: int,
    n_features: int,
    y: pd.Series,
    oof: np.ndarray,
) -> SummaryResult:
    valid_mask = ~np.isnan(oof)
    warmup_rows = int((~valid_mask).sum())

    y_eval = y.to_numpy()[valid_mask]
    oof_eval = oof[valid_mask]
    pred_eval = (oof_eval >= 0.5).astype(np.int8)

    metrics = score_predictions(y_eval, oof_eval)
    threshold, best_f1 = best_f1_threshold(y_eval, oof_eval)
    tn, fp, fn, tp = confusion_matrix(y_eval, pred_eval, labels=[0, 1]).ravel()

    return SummaryResult(
        candidate=candidate,
        base_feature_set=base_feature_set,
        candidate_type=candidate_type,
        cv_mode=cv_mode.value,
        seed_count=seed_count,
        n_rows_scored=int(valid_mask.sum()),
        n_warmup_rows_unscored=warmup_rows,
        n_features=n_features,
        positives_scored=int(y_eval.sum()),
        positive_rate_scored=float(np.mean(y_eval)),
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


def build_oof_frame(
    candidate: str,
    base_feature_set: str,
    candidate_type: str,
    cv_mode: CvMode,
    y: pd.Series,
    oof: np.ndarray,
    base_df: pd.DataFrame,
    config: RunConfig,
) -> pd.DataFrame:
    valid_mask = ~np.isnan(oof)
    return pd.DataFrame(
        {
            "row_index_sorted": np.arange(len(y)),
            "target": y.to_numpy(),
            "oof_proba": oof,
            "has_oof": valid_mask,
            "candidate": candidate,
            "base_feature_set": base_feature_set,
            "candidate_type": candidate_type,
            "cv_mode": cv_mode.value,
            config.timestamp: base_df[config.timestamp].to_numpy(),
        }
    )


def run_bag_for_feature_set(
    frame: pd.DataFrame,
    y: pd.Series,
    base_df: pd.DataFrame,
    feature_set_name: str,
    cv_mode: CvMode,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seeds: list[int],
    config: RunConfig,
) -> BagJobResult:
    candidate = candidate_name_for_feature_set(feature_set_name, len(seeds))
    oof = np.full(shape=len(y), fill_value=np.nan, dtype=float)
    fold_rows: list[FoldResult] = []

    iterator = tqdm(
        enumerate(splits, start=1),
        total=len(splits),
        desc=f"{candidate}/{cv_mode.value}",
        leave=False,
    )

    for fold, (train_idx, valid_idx) in iterator:
        x_train = frame.iloc[train_idx]
        x_valid = frame.iloc[valid_idx]
        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        seed_probas = []
        for model_seed in seeds:
            model = make_model(y_train=y_train, config=config, model_seed=model_seed)
            model.fit(x_train, y_train)
            seed_probas.append(model.predict_proba(x_valid)[:, 1])

        proba = np.mean(np.vstack(seed_probas), axis=0)
        oof[valid_idx] = proba

        y_valid_np = y_valid.to_numpy()
        metrics = score_predictions(y_valid_np, proba)
        valid_start, valid_end = timestamp_range(base_df, valid_idx, config)

        fold_rows.append(
            FoldResult(
                candidate=candidate,
                base_feature_set=feature_set_name,
                cv_mode=cv_mode.value,
                fold=fold,
                seed_count=len(seeds),
                n_train=len(train_idx),
                n_valid=len(valid_idx),
                positives_train=int(y_train.sum()),
                positives_valid=int(y_valid.sum()),
                valid_start_timestamp=valid_start,
                valid_end_timestamp=valid_end,
                n_features=frame.shape[1],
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
        )

    warmup_rows = int(np.isnan(oof).sum())
    if warmup_rows:
        logger.info(
            "{} / {}: {} rows excluded from OOF metrics",
            candidate,
            cv_mode.value,
            warmup_rows,
        )

    summary = summary_from_oof(
        candidate=candidate,
        base_feature_set=feature_set_name,
        candidate_type="bag",
        cv_mode=cv_mode,
        seed_count=len(seeds),
        n_features=frame.shape[1],
        y=y,
        oof=oof,
    )
    oof_df = build_oof_frame(
        candidate=candidate,
        base_feature_set=feature_set_name,
        candidate_type="bag",
        cv_mode=cv_mode,
        y=y,
        oof=oof,
        base_df=base_df,
        config=config,
    )

    return BagJobResult(
        candidate=candidate,
        base_feature_set=feature_set_name,
        oof=oof_df,
        folds=fold_rows,
        summary=summary,
    )


def normalized_weights(raw_weights: dict[str, float]) -> dict[str, float]:
    if not raw_weights:
        raise ValueError("Blend weights cannot be empty.")

    if any(weight < 0.0 for weight in raw_weights.values()):
        raise ValueError(f"Blend weights must be non-negative: {raw_weights}")

    total = float(sum(raw_weights.values()))
    if total <= 0.0:
        raise ValueError(f"Blend weights must sum to positive value: {raw_weights}")

    normalized = {name: weight / total for name, weight in raw_weights.items()}
    normalized_total = sum(normalized.values())
    if not math.isclose(normalized_total, 1.0, abs_tol=BLEND_WEIGHT_TOLERANCE):
        raise ValueError(f"Normalized blend weights do not sum to 1: {normalized}")

    return normalized


def blend_definitions(bag_seed_count: int) -> dict[str, dict[str, float]]:
    b = f"B_bag{bag_seed_count}"
    g = f"G_bag{bag_seed_count}"
    f = f"F_bag{bag_seed_count}"

    raw = {
        "blend_equal": {b: 1.0, g: 1.0, f: 1.0},
        "blend_B_heavy": {b: 0.50, g: 0.25, f: 0.25},
        "blend_BG": {b: 0.50, g: 0.50},
        "blend_BF": {b: 0.50, f: 0.50},
    }
    return {name: normalized_weights(weights) for name, weights in raw.items()}


def blend_oof(
    prediction_map: dict[str, np.ndarray],
    weights: dict[str, float],
) -> BlendOutput:
    weights = normalized_weights(weights)
    missing = [name for name in weights if name not in prediction_map]
    if missing:
        raise KeyError(f"Missing predictions for blend members: {missing}")

    n_rows = len(next(iter(prediction_map.values())))
    proba = np.zeros(n_rows, dtype=float)
    valid_mask = np.ones(n_rows, dtype=bool)

    for name, weight in weights.items():
        member = prediction_map[name]
        if len(member) != n_rows:
            raise ValueError(f"Prediction length mismatch for {name}.")
        member_valid = ~np.isnan(member)
        valid_mask &= member_valid
        proba += weight * np.where(member_valid, member, 0.0)

    proba[~valid_mask] = np.nan
    if np.isnan(proba[valid_mask]).any():
        raise ValueError("Blend produced NaN inside valid rows.")

    return BlendOutput(proba=proba, valid_mask=valid_mask, weights=weights)


def build_blend_results(
    bag_results: list[BagJobResult],
    y: pd.Series,
    base_df: pd.DataFrame,
    cv_mode: CvMode,
    splits: list[tuple[np.ndarray, np.ndarray]],
    config: RunConfig,
) -> list[BagJobResult]:
    cv_bags = [
        result for result in bag_results if result.summary.cv_mode == cv_mode.value
    ]
    prediction_map = {
        result.candidate: result.oof["oof_proba"].to_numpy() for result in cv_bags
    }

    by_candidate = {result.candidate: result for result in cv_bags}
    blends = blend_definitions(config.bag_seeds)
    outputs: list[BagJobResult] = []

    for blend_name, weights in blends.items():
        blend = blend_oof(prediction_map, weights)
        n_features = max(by_candidate[name].summary.n_features for name in weights)

        summary = summary_from_oof(
            candidate=blend_name,
            base_feature_set="+".join(weights),
            candidate_type="blend",
            cv_mode=cv_mode,
            seed_count=config.bag_seeds,
            n_features=n_features,
            y=y,
            oof=blend.proba,
        )
        oof_df = build_oof_frame(
            candidate=blend_name,
            base_feature_set="+".join(weights),
            candidate_type="blend",
            cv_mode=cv_mode,
            y=y,
            oof=blend.proba,
            base_df=base_df,
            config=config,
        )
        fold_rows = fold_results_for_oof(
            candidate=blend_name,
            base_feature_set="+".join(weights),
            candidate_type="blend",
            cv_mode=cv_mode,
            seed_count=config.bag_seeds,
            n_features=n_features,
            y=y,
            oof=blend.proba,
            base_df=base_df,
            splits=splits,
            config=config,
        )

        outputs.append(
            BagJobResult(
                candidate=blend_name,
                base_feature_set="+".join(weights),
                oof=oof_df,
                folds=fold_rows,
                summary=summary,
            )
        )

    return outputs


def fold_results_for_oof(
    candidate: str,
    base_feature_set: str,
    candidate_type: str,
    cv_mode: CvMode,
    seed_count: int,
    n_features: int,
    y: pd.Series,
    oof: np.ndarray,
    base_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    config: RunConfig,
) -> list[FoldResult]:
    del candidate_type  # Reserved for future output schema changes.
    rows: list[FoldResult] = []

    for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
        valid_proba = oof[valid_idx]
        valid_mask = ~np.isnan(valid_proba)
        idx = valid_idx[valid_mask]
        if len(idx) == 0:
            continue

        y_valid = y.iloc[idx].to_numpy()
        proba = oof[idx]
        metrics = score_predictions(y_valid, proba)
        valid_start, valid_end = timestamp_range(base_df, idx, config)

        rows.append(
            FoldResult(
                candidate=candidate,
                base_feature_set=base_feature_set,
                cv_mode=cv_mode.value,
                fold=fold,
                seed_count=seed_count,
                n_train=len(train_idx),
                n_valid=len(idx),
                positives_train=int(y.iloc[train_idx].sum()),
                positives_valid=int(y_valid.sum()),
                valid_start_timestamp=valid_start,
                valid_end_timestamp=valid_end,
                n_features=n_features,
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
        )

    return rows


def build_capacity_curve(oof_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = oof_df[oof_df["has_oof"]].groupby(["candidate", "cv_mode"])

    for (candidate, cv_mode), group in grouped:
        y_true = group["target"].to_numpy()
        proba = group["oof_proba"].to_numpy()

        for capacity in CAPACITY_LEVELS:
            rows.append(
                {
                    "candidate": candidate,
                    "cv_mode": cv_mode,
                    "capacity": capacity,
                    "capacity_pct": int(capacity * 100),
                    "recall": recall_at_capacity(y_true, proba, capacity),
                    "alerts": max(1, int(math.ceil(len(y_true) * capacity))),
                    "positives": int(y_true.sum()),
                }
            )

    return pd.DataFrame(rows)


def build_delta_vs_baseline(
    summary_df: pd.DataFrame,
    baseline_candidate: str,
) -> pd.DataFrame:
    metric_cols = [
        "roc_auc",
        "average_precision",
        "balanced_accuracy_0_5",
        "recall_at_1pct",
        "recall_at_2pct",
        "recall_at_5pct",
        "recall_at_10pct",
        "recall_at_15pct",
        "recall_at_20pct",
    ]

    rows = []
    for cv_mode, group in summary_df.groupby("cv_mode"):
        baseline = group[group["candidate"] == baseline_candidate]
        if baseline.empty:
            continue

        base_row = baseline.iloc[0]
        for _, row in group.iterrows():
            out = {
                "candidate": row["candidate"],
                "cv_mode": cv_mode,
                "baseline_candidate": baseline_candidate,
            }
            for metric in metric_cols:
                out[f"delta_{metric}"] = row[metric] - base_row[metric]
            rows.append(out)

    return pd.DataFrame(rows)


def print_summary_table(summary_df: pd.DataFrame) -> None:
    cols = [
        "candidate",
        "candidate_type",
        "cv_mode",
        "n_features",
        "roc_auc",
        "average_precision",
        "balanced_accuracy_0_5",
        "recall_at_5pct",
        "recall_at_10pct",
        "recall_at_20pct",
    ]

    table = Table(title="XGBoost bag/blend OOF summary", show_lines=False)
    for col in cols:
        justify = (
            "right" if col not in {"candidate", "candidate_type", "cv_mode"} else "left"
        )
        table.add_column(col, justify=justify)

    for _, row in summary_df.loc[:, cols].iterrows():
        table.add_row(
            str(row["candidate"]),
            str(row["candidate_type"]),
            str(row["cv_mode"]),
            str(row["n_features"]),
            fmt_float(row["roc_auc"]),
            fmt_float(row["average_precision"]),
            fmt_float(row["balanced_accuracy_0_5"]),
            fmt_float(row["recall_at_5pct"]),
            fmt_float(row["recall_at_10pct"]),
            fmt_float(row["recall_at_20pct"]),
        )

    CONSOLE.print(table)


def print_split_table(split_quality_df: pd.DataFrame) -> None:
    table = Table(title="Split quality gates", show_lines=False)
    cols = [
        "cv_mode",
        "fold",
        "n_train",
        "n_valid",
        "positives_train",
        "positives_valid",
        "skipped",
        "skip_reason",
    ]
    for col in cols:
        justify = "right" if col.startswith("n_") or "positives" in col else "left"
        table.add_column(col, justify=justify)

    for _, row in split_quality_df.loc[:, cols].iterrows():
        table.add_row(*(str(row[col]) for col in cols))

    CONSOLE.print(table)


def print_best_practices_table() -> None:
    table = Table(title="Best-practices readout", show_lines=True)
    table.add_column("Check", style="bold")
    table.add_column("Why it matters")
    table.add_column("Action")

    rows = [
        (
            "Group-safe time split",
            "Same timestamp can mean same batch/event.",
            "Split on timestamp groups, not raw rows.",
        ),
        (
            "Gap groups",
            "Delayed detection can leak near-future state.",
            "Use --gap-groups if process timing suggests it.",
        ),
        (
            "Numeric coercion audit",
            "Silent string-to-NaN conversion corrupts features.",
            "Fail if new numeric NaNs exceed threshold.",
        ),
        (
            "Bagging",
            "Small rare-event data makes individual XGBoost fits noisy.",
            "Average seed probabilities before blending.",
        ),
        (
            "Simple blend",
            "B/G/F trade off AP, AUC, and capacity recall.",
            "Use fixed normalized blend grid only.",
        ),
        (
            "No stacking / GRU",
            "Too few positives; no true sequence keys.",
            "Defer both.",
        ),
    ]

    for row in rows:
        table.add_row(*row)

    CONSOLE.print(table)


def fmt_float(value: float) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.6f}"


def write_outputs(
    out_dir: Path,
    config: RunConfig,
    feature_manifest_df: pd.DataFrame,
    numeric_audit_df: pd.DataFrame,
    split_quality_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    capacity_df: pd.DataFrame,
    delta_df: pd.DataFrame,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_manifest_df.to_csv(
        out_dir / "xgb_bag_blend_feature_manifest.csv",
        index=False,
    )
    numeric_audit_df.to_csv(
        out_dir / "xgb_bag_blend_numeric_coercion_audit.csv",
        index=False,
    )
    split_quality_df.to_csv(
        out_dir / "xgb_bag_blend_split_quality.csv",
        index=False,
    )
    summary_df.to_csv(out_dir / "xgb_bag_blend_summary.csv", index=False)
    fold_df.to_csv(out_dir / "xgb_bag_blend_folds.csv", index=False)
    oof_df.to_csv(out_dir / "xgb_bag_blend_oof_predictions.csv", index=False)
    capacity_df.to_csv(out_dir / "xgb_bag_blend_capacity_curve.csv", index=False)
    delta_df.to_csv(out_dir / "xgb_bag_blend_delta_vs_B_bag.csv", index=False)

    manifest = config.model_dump(mode="json")
    manifest["drop_candidates_scope"] = "global_unsupervised_full_dataset"
    manifest["validation_note"] = (
        "time_ordered uses timestamp-group-safe expanding folds; "
        "random_stratified is diagnostic only."
    )
    (out_dir / "xgb_bag_blend_run_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )


def run_pipeline(config: RunConfig) -> None:
    config = config.effective()
    configure_logging(config.log_level)
    validate_cpu_plan(config)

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

    feature_sets, feature_manifest_df, numeric_audit_df = build_candidate_feature_sets(
        df=df,
        config=config,
        drop_candidates=drop_candidates,
    )

    sorted_df, sorted_y, sorted_feature_sets = sort_by_timestamp(
        df=df,
        y=y,
        feature_sets=feature_sets,
        config=config,
    )

    seeds = make_seed_list(config.seed, config.bag_seeds)
    logger.info("Bag seeds: {}", seeds)

    time_splits, time_quality = make_group_safe_time_splits(sorted_df, sorted_y, config)
    cv_jobs: list[tuple[CvMode, list[tuple[np.ndarray, np.ndarray]]]] = [
        (CvMode.time_ordered, time_splits)
    ]
    split_quality_parts = [time_quality]

    if config.include_random_cv:
        random_splits, random_quality = make_random_splits(sorted_df, sorted_y, config)
        cv_jobs.append((CvMode.random_stratified, random_splits))
        split_quality_parts.append(random_quality)

    split_quality_df = pd.concat(split_quality_parts, ignore_index=True)

    tasks = [
        (cv_mode, feature_set_name, frame, splits)
        for cv_mode, splits in cv_jobs
        for feature_set_name, frame in sorted_feature_sets.items()
    ]

    logger.info(
        "Training {} bag jobs: {} feature sets × {} CV mode(s) × {} seeds",
        len(tasks),
        len(sorted_feature_sets),
        len(cv_jobs),
        len(seeds),
    )

    def run_task(
        task: tuple[CvMode, str, pd.DataFrame, list[tuple[np.ndarray, np.ndarray]]],
    ) -> BagJobResult:
        cv_mode, feature_set_name, frame, splits = task
        return run_bag_for_feature_set(
            frame=frame,
            y=sorted_y,
            base_df=sorted_df,
            feature_set_name=feature_set_name,
            cv_mode=cv_mode,
            splits=splits,
            seeds=seeds,
            config=config,
        )

    if config.parallel_feature_sets == 1:
        bag_results = [
            run_task(task) for task in tqdm(tasks, desc="bag jobs", total=len(tasks))
        ]
    else:
        bag_results = Parallel(n_jobs=config.parallel_feature_sets, prefer="processes")(
            delayed(run_task)(task) for task in tqdm(tasks, desc="bag jobs")
        )

    blend_results: list[BagJobResult] = []
    for cv_mode, splits in cv_jobs:
        blend_results.extend(
            build_blend_results(
                bag_results=bag_results,
                y=sorted_y,
                base_df=sorted_df,
                cv_mode=cv_mode,
                splits=splits,
                config=config,
            )
        )

    all_results = bag_results + blend_results
    summary_df = pd.DataFrame(asdict(result.summary) for result in all_results)
    fold_df = pd.DataFrame(
        asdict(fold) for result in all_results for fold in result.folds
    )
    oof_df = pd.concat([result.oof for result in all_results], ignore_index=True)

    summary_df = summary_df.sort_values(
        ["cv_mode", "average_precision", "roc_auc", "recall_at_10pct"],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)

    validate_metric_ranges(summary_df)

    baseline = f"B_bag{config.bag_seeds}"
    capacity_df = build_capacity_curve(oof_df)
    delta_df = build_delta_vs_baseline(summary_df, baseline)

    write_outputs(
        out_dir=config.out_dir,
        config=config,
        feature_manifest_df=feature_manifest_df,
        numeric_audit_df=numeric_audit_df,
        split_quality_df=split_quality_df,
        summary_df=summary_df,
        fold_df=fold_df,
        oof_df=oof_df,
        capacity_df=capacity_df,
        delta_df=delta_df,
    )

    print_summary_table(summary_df)
    print_split_table(split_quality_df)
    print_best_practices_table()

    logger.success("Wrote outputs to {}", config.out_dir)
    logger.info("Readout: compare all candidates to {} under time_ordered", baseline)
    logger.info("Readout: keep blend only if time_ordered improves, not random only")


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
    include_random_cv: Annotated[
        bool,
        typer.Option("--include-random-cv", help="Also run random stratified CV."),
    ] = False,
    seed: Annotated[int, typer.Option("--seed")] = SEED,
    bag_seeds: Annotated[
        int,
        typer.Option("--bag-seeds", min=1, max=25, help="Number of seed bags."),
    ] = 3,
    gap_groups: Annotated[
        int,
        typer.Option(
            "--gap-groups",
            min=0,
            help="Timestamp groups skipped between train and validation.",
        ),
    ] = 0,
    min_train_positives: Annotated[
        int,
        typer.Option("--min-train-positives", min=0),
    ] = 1,
    min_valid_positives: Annotated[
        int,
        typer.Option("--min-valid-positives", min=0),
    ] = 1,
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
    allow_oversubscription: Annotated[
        bool,
        typer.Option(
            "--allow-oversubscription",
            help="Allow joblib × XGBoost thread oversubscription.",
        ),
    ] = False,
    n_estimators: Annotated[int, typer.Option("--n-estimators", min=1)] = 800,
    learning_rate: Annotated[float, typer.Option("--learning-rate", min=0.0001)] = 0.03,
    max_depth: Annotated[int, typer.Option("--max-depth", min=1)] = 3,
    min_child_weight: Annotated[
        float,
        typer.Option("--min-child-weight", min=0.0),
    ] = 10.0,
    subsample: Annotated[float, typer.Option("--subsample", min=0.01, max=1.0)] = 0.85,
    colsample_bytree: Annotated[
        float,
        typer.Option("--colsample-bytree", min=0.01, max=1.0),
    ] = 0.75,
    reg_lambda: Annotated[float, typer.Option("--reg-lambda", min=0.0)] = 8.0,
    reg_alpha: Annotated[float, typer.Option("--reg-alpha", min=0.0)] = 1.0,
    gamma: Annotated[float, typer.Option("--gamma", min=0.0)] = 1.0,
    tree_method: Annotated[TreeMethod, typer.Option("--tree-method")] = TreeMethod.hist,
    n_jobs_xgb: Annotated[int, typer.Option("--n-jobs-xgb")] = -1,
    parallel_feature_sets: Annotated[
        int,
        typer.Option(
            "--parallel-feature-sets",
            min=1,
            help=(
                "Parallel jobs across feature sets. Use with lower --n-jobs-xgb "
                "to avoid CPU oversubscription."
            ),
        ),
    ] = 1,
    fast: Annotated[
        bool,
        typer.Option("--fast", help="Use faster audit defaults."),
    ] = False,
    log_level: Annotated[str, typer.Option("--log-level")] = "INFO",
) -> None:
    """Run XGBoost seed-bagging and simple blend experiments."""
    config = RunConfig(
        input_path=input_path,
        drop_candidates_path=drop_candidates_path,
        out_dir=out_dir,
        target=target,
        timestamp=timestamp,
        folds=folds,
        include_random_cv=include_random_cv,
        seed=seed,
        bag_seeds=bag_seeds,
        gap_groups=gap_groups,
        min_train_positives=min_train_positives,
        min_valid_positives=min_valid_positives,
        min_train_size_pct=min_train_size_pct,
        min_timestamp_valid_pct=min_timestamp_valid_pct,
        max_new_numeric_nan_pct=max_new_numeric_nan_pct,
        require_drop_candidates=require_drop_candidates,
        allow_oversubscription=allow_oversubscription,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        gamma=gamma,
        tree_method=tree_method,
        n_jobs_xgb=n_jobs_xgb,
        parallel_feature_sets=parallel_feature_sets,
        fast=fast,
        log_level=log_level,
    )
    run_pipeline(config)


@APP.command()
def doctor() -> None:
    """Check package imports."""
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
        import xgboost

        imports["xgboost"] = xgboost.__version__
    except ImportError:
        imports["xgboost"] = "missing"

    try:
        import pydantic

        imports["pydantic"] = pydantic.__version__
    except ImportError:
        imports["pydantic"] = "missing"

    try:
        import joblib

        imports["joblib"] = joblib.__version__
    except ImportError:
        imports["joblib"] = "missing"

    table = Table(title="Environment doctor")
    table.add_column("Package")
    table.add_column("Version", justify="right")
    for package, version in imports.items():
        table.add_row(package, str(version))
    CONSOLE.print(table)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*use_label_encoder.*",
            category=UserWarning,
        )
        APP()
