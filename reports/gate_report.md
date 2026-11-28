# Confidence gate

- Dataset: `cicids2017`
- Policy: escalate when max_probability < max_prob_threshold OR entropy > entropy_threshold
- Thresholds fitted on: `val`
- Calibrator fitted on: `calibration`
- Target escalation rate: 0.05 - 0.15
- Entropy base: `natural`, grid steps 101
- Zero-day holdout available: True

| Task | Family | Seed | Calibrated | max_prob < | entropy > | Fit rate | Test rate | Test Tier-1-only accuracy | Test error capture |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| multiclass | xgboost | 42 | True | 1.0000 | 0.0005 | 0.1000 | 0.0997 | 1.0000 | 0.9931 |

`Fit rate` is the escalation rate on the split the thresholds were fitted on; `Test rate` applies the frozen thresholds to the test split, which never influenced them.
