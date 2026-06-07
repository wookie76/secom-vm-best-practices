# secom-vm-best-practices
A Practical Virtual Metrology Walkthrough with the SECOM Dataset

# SECOM Virtual Metrology Best-Practices Repository

Leakage-safe, time-aware machine-learning workflow for the public SECOM semiconductor manufacturing dataset.

This repository treats SECOM as a virtual-metrology-style yield-risk project, not a leaderboard toy. The workflow emphasizes data-quality audit, leakage control, time-ordered validation, rare-failure ranking, drift diagnosis, and interpretable engineering review.

## Project stance

No black-box wafer control. Models here support inspection prioritization and engineering review.

Primary question:

> Can sensor and timestamped yield data reveal stable risk signals that help prioritize review and reduce time-to-learning?

## Repository layout

```text
.
├── data/                 # ignored local data folders
│   ├── raw/              # secom.data, secom_labels.data
│   ├── interim/          # combined/audit working files
│   └── processed/        # model-ready datasets
├── docs/                 # data card, model card, order of operations
├── reports/              # ignored generated reports
├── scripts/legacy/       # original one-file experiments, preserved
├── src/secom_vm/         # reusable package code
├── tests/                # smoke tests for core data/audit behavior
├── pyproject.toml        # package + tool config
└── Makefile              # repeatable local commands
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[dev,model]'
```

Place raw UCI files here:

```text
data/raw/secom.data
data/raw/secom_labels.data
```

Build combined CSV:

```bash
secom-vm combine \
  --features data/raw/secom.data \
  --labels data/raw/secom_labels.data \
  --output data/interim/secom_combined.csv
```

Run leakage and bad-feature audit:

```bash
secom-vm audit-features \
  --input data/interim/secom_combined.csv \
  --out-dir reports/feature_audit
```

Run near-constant rare-failure lift audit:

```bash
secom-vm audit-near-constant \
  --input data/interim/secom_combined.csv \
  --feature-audit reports/feature_audit/feature_missing_same_audit.csv \
  --out-dir reports/near_constant_audit
```

Run tests:

```bash
pytest -q
```

## Best-practices order of operations

1. Combine raw feature and label files with explicit schema.
2. Drop hard leaks from model features: `label_raw`, `sample_id`, raw `timestamp`.
3. Use timestamp for sorting, time-aware validation, and drift review.
4. Audit missingness, constants, near-constants, numeric coercion, and target balance.
5. Treat near-constant sensors as ablation candidates, not automatic trash.
6. Train baseline and challenger models with forward-time folds.
7. Report rare-event ranking metrics: ROC AUC, average precision, and recall at fixed inspection capacity.
8. Separate best ranker from best calibrated risk model.
9. Preserve manifests, configuration, and fold windows for each run.
10. Write findings in manufacturing language: yield risk, drift, inspection capacity, engineering review.

## Important leakage rules

Never feed these directly to a model:

| Column | Reason |
|---|---|
| `label_raw` | target duplicate |
| `sample_id` | row ID / order proxy |
| raw `timestamp` | row-order and process-regime proxy |

Timestamp-derived features may be tested later, but only as an explicit ablation under forward-time validation.

## Metrics that matter

For rare manufacturing failures, accuracy is weak. Prefer:

- ROC AUC for ranking sanity.
- Average precision for rare-class ranking.
- Balanced accuracy at a documented threshold.
- Recall at top 1%, 2%, 5%, 10%, 15%, and 20% inspection capacity.
- Fold-by-fold stability by time window.

## Legacy scripts

Original project scripts are preserved in `scripts/legacy/` for reproducibility:

- `combine_secom.py`
- `xgb_oof_bag_blend_runner_v2.py`
- `optbinning_timecv_scorecard_audit_v2.py`

New work should prefer package modules under `src/secom_vm/`.

## Non-goals

- No production tool control.
- No global supervised feature selection before cross-validation.
- No SMOTE-first modeling.
- No model comparison without compatible validation fingerprints.
- No probability claims before fold-local calibration.

