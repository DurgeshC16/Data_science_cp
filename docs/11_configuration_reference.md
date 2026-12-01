# 11. Configuration reference (`configs/config.yaml`)

Every script reads this one file through `src.config.load_config`, which
validates it with pydantic (`src/config.py`). Relative paths are resolved from
the **project root**, not from the current directory, so scripts behave the
same from `make`, a notebook or another folder. Use a different file with
`CONFIG=path.yaml` (Make) or `--config path.yaml` (any CLI).

The served family and gate thresholds are promoted from measured reports with
`make select-model` and `make select-gate`.

## Top level

| Key | Value | Meaning |
| --- | --- | --- |
| `project_name` | `cascade-xid` | label in logs/reports |
| `seed` | `42` | the single seed every stochastic step uses (AGENTS.md rule 1) |

## `paths`

`raw`, `interim`, `processed`, `kb`, `models`, `reports`, `figures` — the
directory layout. `make dirs` creates them.

## `data`

| Key | Value | Meaning |
| --- | --- | --- |
| `dataset` | `cicids2017` | default dataset for the CLI/cascade |
| `raw_glob` | `*.csv` | files read from `data/raw/<dataset>/` |
| `label_column` | `label` | label column after name normalisation |
| `flow_id_column` | `null` | dataset id column to drop, if any |
| `drop_columns` | `[]` | extra columns to drop |
| `dev_sample` | `null` | sample N rows for quick development |
| `label_map` | `configs/label_map.yaml` | raw → unified label mapping |

## `split`

| Key | Value | Rule |
| --- | --- | --- |
| `train` / `val` / `calibration` / `test` | 0.60 / 0.10 / 0.10 / 0.20 | must sum to 1.0 (validated) |
| `stratify` | `true` | stratify on the unified multiclass label |

## `preprocess`

| Key | Value | Meaning |
| --- | --- | --- |
| `impute_strategy` | `median` | `median` \| `mean` \| `drop_rows` (fitted on train) |
| `max_column_missing_fraction` | 0.30 | drop columns missing more than this *in train* |
| `drop_constant_columns` | true | |
| `drop_duplicate_rows` | true | before splitting |
| `scaling` | `standard` | `standard` \| `robust` \| `none` (fitted on train) |
| `class_weighting` | `balanced` | `none` \| `balanced`; rows are never resampled |
| `identifier_patterns` | regex list | columns to drop as identifiers (IPs, MACs, flow ids, timestamps, hosts…) — deliberately does **not** match `destination_port` |
| `extra_identifier_columns` | `[]` | explicit extra identifiers |
| `zeroday_classes` | `[Other, Infiltration]` | held out of all modelling splits (unified or raw label names) |
| `zeroday_max_classes` | 2 | safety cap |

## `tier1`

| Key | Value | Meaning |
| --- | --- | --- |
| `model` | `xgboost` | served family promoted from the benchmark |
| `calibration` | `isotonic` | `none` \| `isotonic` \| `sigmoid` |
| `families` | `[random_forest, xgboost, mlp]` | candidates |
| `tasks` | `[binary, multiclass]` | |
| `seeds` | `[42, 43, 44]` | final-fit seeds (must be unique) |
| `n_jobs` / `inference_n_jobs` | -1 / 1 | threads for training / for scoring |
| `optuna.n_trials` / `time_budget_seconds` / `train_sample_cap` | 20 / 600 / 50000 | per (task, family), tuning uses a seeded stratified train sample |
| `selection.metric` | `macro_f1` | on **validation** |
| `selection.max_p95_latency_ms` | 25.0 | latency budget |
| `selection.tie_breaker` | `accuracy` | |
| `benchmark.latency_calls` / `warmup_calls` | 1000 / 50 | single-flow timing |
| `benchmark.batch_size` / `throughput_max_rows` | 1024 / 50000 | batch timing |
| `benchmark.torch_threads` | 1 | fixed for comparable MLP timing |
| `random_forest.*` | `n_estimators_max` 500, `max_depth_max` 40, `min_samples_leaf_max` 20 | search bounds |
| `xgboost.*` | `n_estimators_max` 500, `max_depth_max` 10, `learning_rate_min/max` 0.01/0.3 | search bounds (min < max validated) |
| `mlp.*` | hidden options `[64,32]`, `[128,64]`, `[128,64,32]`; epochs 60; batch 256; lr 0.001; weight decay 1e-4; dropout 0.1; patience 8 | 2–3 layers validated |

## `gate`

| Key | Value | Meaning |
| --- | --- | --- |
| `max_prob_threshold` / `entropy_threshold` | fitted | promoted p10 thresholds. Runtime profiles also load the fitted tie cutoff from the gate report. |
| `target_escalation_rate_min` / `max` | 0.05 / 0.15 | target band (min ≤ max validated) |
| `use_calibrated_probabilities` | true | |
| `calibrator_fit_split` | `calibration` | `calibration` \| `val` |
| `threshold_fit_split` | `val` | |
| `grid_steps` | 101 | quantile levels in the threshold sweep |
| `entropy_base` | `natural` | `natural` (nats) \| `bits` |

## `shap`

| Key | Value |
| --- | --- |
| `top_k_features` | 3 (features passed to retrieval and the LLM) |
| `benchmark_calls` / `benchmark_warmup_calls` | 100 / 10 |
| `feature_dictionary_path` | `configs/feature_dictionary.yaml` |
| `attack_lookup_path` | `configs/attack_lookup.yaml` |

## `rag`

| Key | Value |
| --- | --- |
| `embedding_model` | `sentence-transformers/all-MiniLM-L6-v2` |
| `index_path` / `passages_path` | `models/kb_index/faiss.index` / `documents.jsonl` |
| `top_k` | 5 passages per escalated flow |
| `min_score` | 0.0 (minimum retrieval score) |
| `chunk_tokens` / `overlap_tokens` | 300 / 50 (overlap < chunk validated) |
| `embedding_batch_size` | 64 |
| `hybrid_alpha` | 0.5 (dense weight in hybrid mode) |
| `cve_path` | `data/kb/cve_curated.csv` |
| `retrieval_eval_path` / `retrieval_report_path` | `data/kb/retrieval_eval.csv` / `reports/retrieval_eval.json` |

## `llm`

| Key | Value | Note |
| --- | --- | --- |
| `backend` | `ollama` | local Ollama server |
| `base_url` | `http://localhost:11434` | |
| `model` | `llama3.1:8b` | any local tag served by Ollama |
| `temperature` | 0.0 | deterministic decoding |
| `max_tokens` | 512 | |
| `timeout_seconds` | 120 | |
| `require_grounded_ids` | true | reject IDs absent from retrieved passages |
| `prompt_version` | `prompt_v1` | original default. The dashboard defaults to the compact `prompt_v2`. |
| `max_retries` | 2 | capped at 2 in code |
| `cache_path` | `models/tier2_cache.json` | |

## `pipeline`

| Key | Value |
| --- | --- |
| `batch_size` | 256 |
| `tier2_concurrency` | 4 |
| `tier2_policy` | `override` by default for the CLI, `explanation_first` by default in the dashboard |
| `run_stats_path` | `reports/run_stats.json` |

## `eval`

| Key | Value | Note |
| --- | --- | --- |
| `sample_cap` | 2000 | max flows scored in evaluation (bounds LLM calls) |
| `calibration_bins` | 15 | ECE / reliability bins |
| `bootstrap_resamples` | 1000 | resampling for experiment confidence intervals |
| `confidence_level` | 0.95 | |
| `metrics` | accuracy, macro_f1, per_class_recall, escalation_rate, tier2_latency_ms | planned |

## Other config files

| File | Purpose |
| --- | --- |
| `configs/label_map.yaml` | raw → unified (10-class) + binary labels for CICIDS2017 and CICIoT2023; uncertain mappings flagged |
| `configs/attack_lookup.yaml` | draft class → ATT&CK candidates, all `needs_human_verification: true` |
| `configs/feature_dictionary.yaml` | plain-English meanings for features (currently empty) and percentile wording rules |
