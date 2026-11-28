# Tier-1 benchmark

- Dataset: `cicids2017`
- Seeds: 3 (42, 43, 44)
- Tasks: binary, multiclass
- Families: random_forest, xgboost, mlp
- Features: 69
- Tuning: Optuna, objective `val_macro_f1`, 20 trials and 600.0 s budget per (task, family), train fit / validation score
- Inference threads: 1 (training used n_jobs=-1)
- Latency protocol: 1000 single-flow calls after 50 warm-up calls; batch size 1024 over at most 50000 test rows
- Test split: evaluated once per seed after every task/family was tuned; never used for tuning or selection
- `accuracy_per_ms` = test accuracy divided by median single-flow latency (ms)

Values are mean ± std across seeds.

| Task | Family | Test accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | Val macro F1 | Size (bytes) | Train (s) | Latency med (ms) | p95 (ms) | Throughput (flows/s) | Acc/ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| binary | random_forest | 0.9990 ± 0.0000 | 0.9976 ± 0.0000 | 0.9987 ± 0.0000 | 0.9981 ± 0.0000 | 0.9990 ± 0.0000 | 0.9981 ± 0.0000 | 60776193 ± 161396 | 317.11 ± 3.14 | 3.236 ± 0.006 | 3.579 ± 0.021 | 55988 ± 1119 | 0.3087 ± 0.0005 |
| binary | xgboost | 0.9991 ± 0.0000 | 0.9977 ± 0.0000 | 0.9993 ± 0.0000 | 0.9985 ± 0.0000 | 0.9991 ± 0.0000 | 0.9983 ± 0.0000 | 1540389 ± 13041 | 35.99 ± 0.78 | 0.324 ± 0.107 | 0.371 ± 0.096 | 612755 ± 66068 | 3.2834 ± 0.9095 |
| binary | mlp | 0.9937 ± 0.0006 | 0.9861 ± 0.0022 | 0.9916 ± 0.0005 | 0.9888 ± 0.0010 | 0.9937 ± 0.0006 | 0.9888 ± 0.0011 | 31386 ± 0 | 161.61 ± 39.64 | 0.043 ± 0.001 | 0.051 ± 0.004 | 1734856 ± 123654 | 22.8953 ± 0.7774 |
| multiclass | random_forest | 0.9922 ± 0.0002 | 0.8596 ± 0.0020 | 0.9931 ± 0.0000 | 0.8749 ± 0.0015 | 0.9948 ± 0.0001 | 0.8760 ± 0.0017 | 57559014 ± 614359 | 543.35 ± 2.87 | 5.920 ± 0.074 | 6.424 ± 0.085 | 31222 ± 59 | 0.1676 ± 0.0021 |
| multiclass | xgboost | 0.9991 ± 0.0000 | 0.9516 ± 0.0001 | 0.9938 ± 0.0002 | 0.9693 ± 0.0000 | 0.9991 ± 0.0000 | 0.9712 ± 0.0002 | 4753677 ± 10664 | 129.29 ± 4.12 | 0.465 ± 0.118 | 0.523 ± 0.123 | 276238 ± 1979 | 2.2581 ± 0.6630 |
| multiclass | mlp | 0.9650 ± 0.0105 | 0.6850 ± 0.0342 | 0.9818 ± 0.0061 | 0.7342 ± 0.0202 | 0.9719 ± 0.0105 | 0.7348 ± 0.0218 | 83713 ± 37 | 618.02 ± 384.58 | 0.130 ± 0.117 | 0.170 ± 0.123 | 875330 ± 438185 | 11.6710 ± 7.1151 |

## Selected default Tier-1 model

- Rule: highest mean val.macro_f1 subject to mean p95 latency <= 25.0 ms
- Selected: **xgboost / multiclass**
- Validation metric: 0.9712
- Mean p95 latency: 0.523 ms
- Mean test macro-F1 (reported, not used for selection): 0.9693
- Latency-budget fallback used: False

Confusion-matrix figures: `reports/figures/tier1_confusion_<task>_<family>.png`.

> Numbers in this file are written only by an actual benchmark run. If the dataset is absent, the command exits without writing this file.
