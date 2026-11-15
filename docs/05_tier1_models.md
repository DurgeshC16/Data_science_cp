# 5. Tier 1: training, benchmarking and choosing the model

Tier 1 is the fast model that scores **every** flow. This step trains several
candidate models, measures them carefully and picks one default.

Command: `make tier1-benchmark DATASET=cicids2017`
Code: `src/tier1/train.py`

## 5.1 Candidates

Three model families × two tasks = six candidates.

| Family | Implementation | Imbalance handling |
| --- | --- | --- |
| Random Forest | `sklearn.ensemble.RandomForestClassifier` | `class_weight` dict |
| XGBoost | `xgboost.XGBClassifier`, `tree_method=hist` | `sample_weight` |
| MLP | `TorchMLP`: 2–3 ReLU hidden layers + dropout (PyTorch, CPU) | weighted cross-entropy |

| Task | Target column | Classes |
| --- | --- | --- |
| `binary` | `binary_label` | `Normal`, `Attack` |
| `multiclass` | `multiclass_label` | the unified classes present in train (7 for CICIDS2017 after the zero-day holdout) |

## 5.2 The benchmark protocol

```
Phase A — tuning (train + val only, test never loaded into the objective)
  for each (task, family):
      Optuna TPE search, seeded with config.seed
      fit on TRAIN  →  score macro-F1 on VAL
      stop after tier1.optuna.n_trials (20) or time_budget_seconds (600 s)

Phase B — final fits and reporting (only after ALL tuning has finished)
  for each (task, family) and each seed in tier1.seeds (42, 43, 44):
      refit best params on TRAIN
      evaluate on VAL and TEST
      measure single-flow latency (1,000 calls after 50 warm-up calls)
      measure batch throughput (up to 50,000 test rows, batch 1,024)
      save model artifact
  aggregate the three seeds as mean ± std
  choose the default model (rule below)
  write reports/tier1_benchmark.{json,md} + confusion-matrix figures
```

Why it is structured this way:

- **Validation picks, test reports.** Choosing a model by its test score would
  make the test split part of training. Test numbers are labelled "reported,
  not used for selection".
- **Three seeds** show how much the result depends on randomness.
- **Refits use train only** (not train+val), because validation has already
  been used to choose hyper-parameters.
- **MLP early stopping uses validation**, never test.

### Search spaces (`configs/config.yaml` → `tier1`)

| Family | Searched hyper-parameters |
| --- | --- |
| Random Forest | `n_estimators` 50–500 (step 50), `max_depth` 2–40, `min_samples_leaf` 1–20 (log), `max_features` sqrt/log2 |
| XGBoost | `n_estimators` 50–500, `max_depth` 2–10, `learning_rate` 0.01–0.3 (log), `subsample`, `colsample_bytree`, `min_child_weight`, `gamma` |
| MLP | hidden layers `[64,32]` / `[128,64]` / `[128,64,32]`, learning rate, dropout, weight decay, batch size 128/256/512; up to 60 epochs, patience 8 |

## 5.3 What is measured

| Metric | Meaning |
| --- | --- |
| accuracy, macro / weighted precision, recall, F1 | standard classification quality; **macro-F1** treats every class equally, which matters with rare attacks |
| per-class precision / recall / F1 / support | which attack types are missed |
| confusion matrix | figure per (task, family) |
| model size (bytes), training time | cost of the model |
| single-flow latency median / p95 (ms) | how fast one flow is scored; measured with `inference_n_jobs = 1` |
| batch throughput (flows/s) | how fast large batches are scored |
| `accuracy_per_ms` | test accuracy ÷ median single-flow latency (defined in the report) |

**Why `inference_n_jobs = 1`:** Random Forest's `predict_proba` spins up worker
threads on every call, so a one-flow call with all cores mostly measures thread
start-up. Pinning to one thread gave a fairer measurement (Phase 3 decision in
`docs/PROGRESS.md`, observed on a synthetic fixture only).

## 5.4 How the default model is chosen

Rule (`tier1.selection`):

> highest mean **validation macro-F1** among candidates whose mean **p95
> single-flow latency ≤ 25 ms**; ties broken by validation accuracy. If none
> meets the latency budget, the lowest-latency model is chosen and
> `fallback_used: true` is recorded.

The winner is written to `reports/tier1_benchmark.json` under
`selection.chosen` and `chosen_default`. `configs/config.yaml` →
`tier1.model` is still the Phase-0 placeholder (`random_forest`) and should be
updated to match once a real benchmark exists. The cascade itself reads the
choice from the benchmark report, not from `tier1.model`.

> **Design caveat.** The rule compares binary and multiclass candidates in one
> pool. Binary macro-F1 is usually easier to achieve than 7-class macro-F1, so a
> binary model is likely to win. That has knock-on effects: a binary Tier 1 only
> says "Attack", so Tier-1-only records get no static ATT&CK tag; on the other
> hand, SHAP currently supports **only** binary tree models. This trade-off
> needs an explicit decision (see the roadmap).

## 5.5 Artifacts

- `models/tier1/<dataset>_<task>_<family>_seed<seed>.joblib` (RF/XGBoost) or
  `.pt` (MLP: state dict + architecture). Each payload carries labels, feature
  names, seed and hyper-parameters, with `n_jobs` already pinned for inference.
- `reports/tier1_benchmark.json` — tuning results, all 18 runs, 6 aggregates,
  selection block, environment versions, git commit.
- `reports/tier1_benchmark.md` — comparison table.
- `reports/figures/tier1_confusion_<task>_<family>.png`.

Reload a model with `src.tier1.train.load_tier1_model(path)` or
`trained_model_from_artifact(path, task, family, seed)`.

## 5.6 Current status on CICIDS2017

- **No completed benchmark.** `reports/tier1_benchmark.json` does not exist.
- A run was started on 2026-10-20. It finished tuning and saved one final
  model, `models/tier1/cicids2017_binary_random_forest_seed42.joblib` (~31 MB),
  plus `reports/figures/tier1_confusion_binary_random_forest.png`, and then
  stopped (the log notes an environment restart). File timestamps show about
  two hours between the processed splits being written (18:52) and that first
  model (20:49).
- The benchmark keeps all results in memory and only writes the JSON at the
  very end, so an interrupted run loses everything except saved model files.
  There is no resume option yet.
- All Tier-1 metrics on CICIDS2017 are therefore **not measured**.

## 5.7 Useful options

```bash
python -m src.tier1.train --dataset cicids2017 --help
# e.g. a cheaper run:
python -m src.tier1.train --dataset cicids2017 --tasks binary --families random_forest,xgboost --n-trials 5 --time-budget 300
```

Overrides exist for tasks, families, seeds, trial count, time budget and
input/output directories.
