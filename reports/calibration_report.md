# Probability calibration

- Dataset: `cicids2017`
- Method: `isotonic` (fitted on the `calibration` split)
- ECE / reliability bins: 15
- Test split: reported only, never used to fit the calibrator

| Task | Family | Seed | Split | Rows | Accuracy | ECE raw | ECE calibrated | Brier raw | Brier calibrated | Log loss raw | Log loss calibrated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| multiclass | xgboost | 42 | train | 1513389 | 0.9994 | 0.0006 | 0.0004 | 0.0015 | 0.0011 | 0.0040 | 0.0024 |
| multiclass | xgboost | 42 | val | 252231 | 0.9991 | 0.0008 | 0.0002 | 0.0018 | 0.0016 | 0.0054 | 0.0042 |
| multiclass | xgboost | 42 | calibration | 252232 | 0.9991 | 0.0009 | 0.0001 | 0.0020 | 0.0016 | 0.0057 | 0.0033 |
| multiclass | xgboost | 42 | test | 504463 | 0.9991 | 0.0007 | 0.0002 | 0.0017 | 0.0015 | 0.0049 | 0.0038 |

> Accuracy is unchanged by a monotone per-class calibration only when the argmax is preserved; the multiclass path renormalises rows, so a small difference is expected. Uncalibrated classes are listed per run under `identity_classes` in the JSON report.
