# Order of Operations

## Phase 0 — Ground truth and schema

- Keep raw UCI files immutable under `data/raw/`.
- Build `secom_combined.csv` once from raw features and labels.
- Normalize target to `target_fail`: pass `0`, fail `1`.
- Preserve `label_raw` for audit only.

## Phase 1 — Data-quality audit

- Count missingness by sensor.
- Count top-value dominance by sensor.
- Identify constant and near-constant signals.
- Check timestamp parse rate, uniqueness, monotonicity, and rank correlation with `sample_id`.
- Emit CSV artifacts, not screenshots only.

## Phase 2 — Feature triage

- Hard-drop direct leaks from feature matrix.
- Treat raw timestamp as validation axis, not model input.
- Test near-constant sensors for rare-failure lift.
- Build ablations: all sensors, drop candidates, missing indicators, sentinel indicators for trees.

## Phase 3 — Validation

- Primary: timestamp-ordered folds with optional group gap.
- Diagnostic only: random stratified CV.
- Require minimum positives per train and validation fold.
- Record fold windows and skipped folds.

## Phase 4 — Modeling

- Start with simple baselines.
- Use conservative XGBoost or tree ensembles for ranking.
- Use logistic or scorecard-style models for interpretability.
- Avoid global supervised selection.
- Fit all supervised transforms inside each fold.

## Phase 5 — Reporting

- Report top-k recall at inspection capacity.
- Separate ranking quality from calibration quality.
- Include drift/fold instability warnings.
- Translate model metrics into manufacturing review value.
