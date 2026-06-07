# Data Card

## Dataset

SECOM semiconductor manufacturing dataset.

## Expected raw files

```text
data/raw/secom.data
data/raw/secom_labels.data
```

## Combined schema

| Column | Meaning | Model use |
|---|---|---|
| `sample_id` | generated row index | audit only |
| `timestamp` | measurement timestamp | split/drift only |
| `label_raw` | original label, `-1` or `1` | audit only |
| `target_fail` | normalized target, `0` pass and `1` fail | target |
| `sensor_000`... | anonymized numeric sensor readings | candidate features |

## Known hazards

- High class imbalance.
- Many anonymized sensors.
- Missing values.
- Near-constant sensors.
- Timestamp can encode row order.
- No tool, chamber, product, route, recipe, lot, or wafer keys.

## Responsible interpretation

This dataset can demonstrate workflow discipline. It cannot prove root cause without richer manufacturing context and designed experiments.
