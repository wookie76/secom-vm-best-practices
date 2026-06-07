# Model Card

## Intended use

Yield-risk ranking and inspection prioritization research on public SECOM data.

## Not intended use

- Automated process control.
- Causal claims.
- Production wafer disposition.
- Claims that a sensor caused a failure.

## Validation

Primary validation must be time-ordered. Random CV is diagnostic only.

## Required outputs per run

- Run manifest.
- Feature manifest.
- Fold metrics.
- OOF predictions.
- Capacity-recall curve.
- Numeric coercion audit.
- Split quality table.

## Model families

- Baseline rules and simple rankers.
- XGBoost / tree ensembles for ranking.
- Logistic scorecard / OptBinning for interpretable risk ranges.
- Calibration only fold-local or OOF-safe.

## Review checklist

- Does candidate beat naive baseline?
- Are fold windows documented?
- Are all supervised transforms fold-local?
- Are raw ID/time/leak columns excluded?
- Is top-k recall stable across time?
- Are probability claims calibrated?
