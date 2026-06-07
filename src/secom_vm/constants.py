from __future__ import annotations

TARGET_COL = "target_fail"
TIMESTAMP_COL = "timestamp"
LABEL_RAW_COL = "label_raw"
SAMPLE_ID_COL = "sample_id"
SENSOR_PREFIX = "sensor_"

DROP_ALWAYS = {SAMPLE_ID_COL, LABEL_RAW_COL, TARGET_COL, TIMESTAMP_COL}
CAPACITY_LEVELS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20)
SEED = 314159
