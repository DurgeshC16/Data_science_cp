# Cascade-XID — Progress Log

Append-only. New entries go at the **bottom**. Never edit or delete earlier
entries. Metrics are only recorded here once they have actually been measured;
unmeasured items are marked "not measured".

---

## Phase 0 — Repository scaffold (2026-10-18)

### Done

- Created the directory layout: `data/{raw,interim,processed,kb}`, `models/`,
  `reports/figures/`, `configs/`, `src/{data,tier1,gate,explain,rag,tier2,pipeline,eval}`,
  `tests/`, `notebooks/`, `docs/`.
- `requirements.txt`: Python 3.11 dependencies pinned with `==` (numpy, pandas,
  pyarrow, scikit-learn, xgboost, shap, torch, optuna, sentence-transformers,
  faiss-cpu, pydantic, pyyaml, matplotlib, pytest, typer, tqdm, requests,
  streamlit, plus pinned transitive pins for transformers/tokenizers/
  huggingface-hub).
- `requirements-dev.txt`: `ruff` pinned, installed by `make setup` for `make lint`.
- `configs/config.yaml`: paths, seed 42, 70/15/15 split, Tier-1 settings, gate
  thresholds (placeholders), SHAP, RAG, local LLM backend, evaluation cap.
- `src/config.py`: typed pydantic loader with validation (split sums to 1, gate
  range ordering) and `ensure_directories`.
- `src/schema.py`: `OutputRecord` with the nine fixed output fields; ATT&CK ids
  validated against `T####` / `T####.###`.
- `Makefile`: `setup`, `test`, `lint` (+ `venv`, `install`, `dirs`, `clean`);
  overridable `PYTHON`, `VENV`, `CONFIG`.
- `tests/test_smoke.py`: layout, config, output schema, requirements pinning and
  Makefile target checks. `make setup` → PASS, `make test` → 100 % PASS (see
  verification note below).
- `AGENTS.md` with project summary, architecture, output-record contract and
  rules (seeds, leakage, configurability, JSON metrics, typing, no fabrication,
  stop-instead-of-fake, append-only log).

### Decisions

- **`numpy==1.26.4` pinned explicitly.** `faiss-cpu==1.8.0.post1` and
  `shap==0.46.0` are built against the NumPy 1.x ABI on this platform; allowing
  pip to resolve NumPy 2.x risks import failures.
- **Output schema enforces ATT&CK id shape and tier/LLM consistency** rather than
  trusting the LLM. `tier_reached == 1` may not cite retrieved evidence, and
  `llm_invoked` implies Tier 2. This makes fabricated/invalid ids fail loudly.
- **Gate thresholds are placeholders.** `max_prob_threshold: 0.75` and
  `entropy_threshold: 1.0` are starting points only and are *not* reported as
  calibrated; Phase 3 must fit them on the validation split and record the
  resulting escalation rate.
- **LLM backend = Ollama** (`http://localhost:11434`, `llama3.1:8b`) as the
  local open-weight default. No hosted API is used.
- **Config paths resolve from the project root**, not the current working
  directory, so scripts run identically from `make` and from notebooks.
- **`src/config.py` and `src/schema.py` live at the package root** (outside the
  eight pipeline subpackages) because they are shared by every stage.
- **`py.project` is deliberately absent** for now; the repo is not packaged, and
  `pytest.ini` supplies `pythonpath = .`. Revisit if an installable distribution
  is needed.

### Environment / setup notes

- Host: Windows 10/11, Git Bash. `make` was not installed; GNU Make 3.82.90
  (`mingw32-make`) was already present in `C:\MinGW\bin` and was exposed as
  `make.exe` in that directory (outside the repo).
- Python 3.11 is available via the `py -3.11` launcher; the venv is `.venv`
  (git-ignored).
- Setup/install log: `reports/setup.log`.

### Metrics

- None yet — no dataset has been downloaded and no model has been trained.
  Nothing in this phase is a measured result.

### Open issues

- `data/raw/` is empty: no dataset selected (`data.dataset` is `null` in
  `config.yaml`). Phase 1 must record the exact dataset, version/checksum and
  licence before any modelling.
- `data/kb/` is empty: ATT&CK and CVE passages still need to be sourced with
  provenance. No ATT&CK/CVE ids may be written into the KB until then.
- Tier-1 model, calibrator and gate thresholds are uncalibrated placeholders.
- No LLM backend has been contacted; Ollama availability and the model tag are
  unverified.
- `torch` installs the default PyPI wheel for this platform; GPU acceleration is
  not configured.

### Verification

- `make setup` and `make test` were executed on 2026-10-18; results are appended
  below in the Phase 0 verification entry once the install finished.

---

## Phase 1 — Data loading and EDA (2026-10-18)

_This entry is written after the fact: the Phase 1 code was committed as
`986b661` ("Phase 1 implemented") without a log entry. It records only what
actually exists; no metric below is invented._

### Done

- `src/data/loader.py`: loads every `*.csv` in `data/raw/cicids2017/` or
  `data/raw/ciciot2023/` into one DataFrame, normalises column names (strip
  whitespace, snake_case), and handles the documented CICIDS2017 quirks (leading
  spaces in names, the duplicated `Fwd Header Length` column, `±inf` -> `NaN`,
  en/em-dash and casing inconsistencies in labels, UTF-8 -> latin-1 fallback).
  Cleansed frames are written to `data/interim/<dataset>.parquet`; `data.dev_sample`
  / `--dev-sample N` samples with the configured seed.
- Missing or empty dataset folders print download instructions and raise
  `DataNotFoundError`; nothing is synthesised.
- `src/data/eda.py`: `reports/eda_<dataset>.md` plus figures for shape, dtypes,
  class counts/percentages (log-scale bar chart), missing/inf per column,
  constant columns, duplicate-row percentage, correlated pairs above 0.95 and
  ten key feature distributions per class.
- `configs/label_map.yaml`: unified 10-class taxonomy plus binary Normal/Attack
  view. Coverage verified by script: 15/15 CICIDS2017 and 35/35 CICIoT2023 known
  raw labels mapped. Uncertain entries are flagged, not guessed: `HEARTBLEED`
  -> `Other`, `DDoS-SlowLoris` -> `DDoS`, `Backdoor_Malware` -> `Infiltration`.
- `tests/test_loader.py`: 40 tests covering column normalisation, the CICIDS2017
  quirks, `inf`/`NaN` handling, label normalisation, `DataNotFoundError` and
  label-map coverage/taxonomy validity.
- `Makefile`: `load-*` and `eda-*` targets with optional `DEV_SAMPLE`.

### Decisions

- CICIDS2017 labels are upper-cased and dash-normalised for matching; CICIoT2023
  labels keep their original casing. The label map matches case-insensitively
  with whitespace collapsed, so loader casing changes cannot silently drop rows.
- Duplicate handling, identifier removal and the shortcut documentation were
  deliberately deferred to Phase 2 so that they happen in one place before the
  split.

### Metrics

- **Not measured.** `data/raw/` is still empty (only `.gitkeep`), so no loader
  or EDA run has ever seen real data. Class counts, imbalance ratios, missing/inf
  counts, duplicate percentages and correlated pairs are all "not measured".
- Consequently `reports/eda_cicids2017.md` and `reports/eda_ciciot2023.md` do
  **not** exist. They will be generated by `make eda-*` once the CSVs are in place.

### Open issues

- Datasets are not downloaded; every data-dependent acceptance item is blocked.
- `make lint` was not run in Phase 1 because `ruff` (declared in
  `requirements-dev.txt`) was not installed in `.venv`. Phase 2 installed it and
  fixed the resulting findings.

### Verification

- `python -m pytest tests/test_loader.py tests/test_smoke.py` -> PASS on
  2026-10-18.
- Both loaders were invoked against the empty raw directories; each printed
  download instructions and raised `DataNotFoundError` (exit code 1 through the
  CLI), i.e. the stop-instead-of-fake rule holds.

---

## Phase 2 — Leak-free preprocessing and splits (2026-10-18)

### Done

- `src/data/preprocess.py`:
  - structural cleaning before any split: `±inf` -> `NaN`, exact duplicate rows
    dropped, identifier columns dropped by configurable regexes (IPs, MACs, host
    addresses, `flow_id`, timestamps), constant columns dropped;
  - label unification through `configs/label_map.yaml` with a hard failure on
    unmapped labels;
  - zero-day holdout taken **before** splitting and written to
    `data/processed/zeroday_test.parquet` (plus a per-dataset copy);
  - stratified 60/10/10/20 train/val/calibration/test split on the unified
    multiclass label;
  - train-only imputation and scaling; fitted `FittedPreprocessor` (imputer
    values + sklearn scaler) saved to `models/<dataset>_preprocessor.joblib`,
    feature list and dtypes to `models/<dataset>_features.json`;
  - balanced class weights computed from train only and saved to
    `models/<dataset>_class_weights.json`; no resampling anywhere;
  - `reports/split_summary.md` (per-class counts and percentages per split,
    cleaning stats, retained shortcut risks) and `reports/split_summary.json`
    (same numbers plus config, seed and git commit).
  - `--propose-zeroday` prints the rarest attack classes as candidates, sorted by
    measured counts.
- `src/config.py` + `configs/config.yaml`: `split.calibration` added and the
  fractions changed to 60/10/10/20 as specified; new `preprocess` block
  (impute strategy, missing-fraction cutoff, dedupe/constant/identifier
  switches, scaling, class weighting, zero-day classes and their cap).
- `tests/test_preprocess.py`: 20 tests on a synthetic fixture proving split
  disjointness, class-proportion preservation (absolute tolerance 0.02),
  holdout absence from every modelling split, train-only scaler/imputer
  statistics, duplicate removal before splitting, identifier/constant column
  removal, weights-only imbalance handling, artifact round-trip and the report
  contents.
- `Makefile`: `preprocess-cicids2017`, `preprocess-ciciot2023` targets.
- Installed the already-pinned `scikit-learn==1.5.2` and `ruff==0.6.8` into
  `.venv` (they were declared but absent), then fixed four pre-existing lint
  findings in `src/data/eda.py` and `tests/test_smoke.py`.

### Decisions

- **60/10/10/20 replaces the earlier 70/15/15 contract.** The calibration split
  is a first-class, disjoint frame used only for the probability calibrator and
  the gate thresholds; `SplitConfig` now requires all four fractions and
  `test_smoke.py` asserts the new contract (the old assertion summed three
  fractions and would otherwise have been silently wrong).
- **Median imputation is the default.** Flow-feature distributions are
  heavy-tailed; dropping rows would delete whole attack classes. `mean` and
  `drop_rows` remain selectable, and `max_column_missing_fraction` (0.30) drops
  columns that are mostly missing *in train* rather than imputing them.
- **Missingness cutoff and scaling are fitted on train only.** Column removal
  and imputer values are computed from the train frame; val/calibration/test
  inherit them unchanged. Only the label-free structural steps (dedupe,
  constant columns, identifier regexes) run over the whole pool, and those do
  not use the target.
- **Identifier detection is regex-based and deliberately does not match
  `destination_port`.** That column is retained and documented as a shortcut
  risk in both the module docstring and `reports/split_summary.md`; an ablation
  is required before any generalisation claim.
- **Zero-day classes may be given as a unified class or as a raw dataset label.**
  Raw labels are resolved through the label map, so an EDA-derived name works
  directly; the resolved unified classes are logged. Unknown names raise.
- **Rows are never resampled.** Imbalance handling is a class-weight option
  only, computed from train counts and handed to Tier 1 later.
- **The split summary merges per dataset.** Processing a second dataset updates
  only its own section, so both datasets' counts stay in one file.

### Metrics

- **Not measured on real data.** `data/raw/` is still empty, so no split,
  imbalance ratio or class-weight vector exists for CICIDS2017 or CICIoT2023.
  `reports/split_summary.md` and `reports/split_summary.json` are therefore not
  yet present for the real datasets; running `make preprocess-*` will write them.
- The numbers exercised by `tests/test_preprocess.py` come from a synthetic
  fixture and are **not** dataset results.

### Zero-day candidates (proposed, counts not measured)

- CICIDS2017: `HEARTBLEED` and `WEB ATTACK - SQL INJECTION`.
- CICIoT2023: `Backdoor_Malware` and `Uploading_Attack`.
- Rationale: semantic rarity of the attack type, not measured counts. The EDA
  that would confirm the rare classes cannot run while `data/raw/` is empty, so
  `preprocess.zeroday_classes` is left empty until measured class counts exist.
  `--propose-zeroday` will rank real candidates from the loaded data.

### Open issues

- Datasets still absent: the end-to-end preprocessing acceptance artifact
  (`reports/split_summary.md` with real class counts) is blocked.
- Zero-day class choice must be confirmed against measured EDA counts.
- A class with fewer than 4 rows cannot be stratified across four splits;
  preprocessing raises and asks for it to be moved to the zero-day holdout.
- `destination_port` shortcut risk is documented but not yet ablated.

### Verification

- `python -m pytest` -> PASS (all suites).
- `python -m ruff check src tests` -> PASS.
- `python -m src.data.preprocess --dataset cicids2017` against the empty raw
  directory -> download instructions printed, exit code 1 (no fabricated split).
---

## Phase 3 — Tier-1 training and benchmark (2026-10-19)

### Done

- `src/tier1/train.py` (new):
  - loads the Phase-2 parquet splits plus `models/<dataset>_features.json`,
    verifies every feature is present and that no `flow_id` appears in two
    splits (`load_processed_splits`);
  - three model families: `RandomForestClassifier`, `XGBClassifier`
    (`tree_method=hist`) and `TorchMLP`, a feed-forward network with 2-3 ReLU
    hidden layers and dropout;
  - both tasks: `binary` (Normal/Attack) and `multiclass` (10-class unified
    taxonomy), taken from the Phase-2 label columns;
  - a bounded Optuna search (`tier1.optuna.n_trials` + `time_budget_seconds`,
    TPE sampler seeded from `seed`) that fits on **train** and maximises
    **validation** macro-F1; the test split is not a parameter of
    `tune_hyperparameters`;
  - final fits for every configured seed, then one test evaluation per seed
    (`compute_metrics`: accuracy, macro/weighted precision, recall and F1,
    per-class precision/recall/F1/support, confusion matrix);
  - `measure_latency` (single-flow `predict_proba`, median/p95/mean over
    `benchmark.latency_calls` calls after `warmup_calls`), and
    `measure_batch_throughput` (flows/sec on up to
    `benchmark.throughput_max_rows` test rows);
  - `save_model` / `load_tier1_model` for `.joblib` (sklearn) and `.pt`
    (state dict + architecture) artifacts, returning the on-disk size;
  - `aggregate_runs` (mean +/- sample std across seeds) and
    `select_default_model` (configurable latency-constrained rule);
  - report writers: `reports/tier1_benchmark.json`,
    `reports/tier1_benchmark.md` (comparison table) and
    `reports/figures/tier1_confusion_<task>_<family>.png`;
  - CLI (`python -m src.tier1.train --dataset ...`) with overrides for tasks,
    families, seeds, trial count, time budget and directories.
- `src/config.py` + `configs/config.yaml`: `tier1` reworked into `families`,
  `tasks`, `seeds` (3 seeds), `n_jobs`, `inference_n_jobs`,
  `optuna{n_trials,time_budget_seconds}`, `selection{metric,max_p95_latency_ms,
  tie_breaker}`, `benchmark{latency_calls,warmup_calls,batch_size,
  throughput_max_rows,torch_threads}`, `random_forest`, `xgboost` and `mlp`
  search bounds, with validators (2-3 MLP layers, unique seeds, non-empty
  lists, ordered XGBoost learning-rate bounds).
- `Makefile`: `tier1-benchmark` target (`DATASET ?= cicids2017`).
- `src/tier1/__init__.py`: lazy exports via a module-level `__getattr__` so that
  `python -m src.tier1.train` does not import the module twice (eager imports
  triggered a runpy warning on the `make tier1-benchmark` path).
- `tests/test_tier1.py`: 22 tests on a synthetic fixture in the real on-disk
  format - disjoint splits and duplicate-`flow_id` rejection, hand-computed
  metric values, per-family fit/predict/save/load round trips (RF, XGBoost,
  MLP), latency/throughput measurement, validation-only tuning objective
  (test labels are corrupted so a test-peeking tuner would score differently),
  trial/budget bounds, mean +/- std aggregation, both selection-rule branches,
  inference-thread pinning, full benchmark artifacts, empty-data CLI exit code,
  and config/Makefile contracts.
- Installed the already-pinned `xgboost==2.1.1`, `optuna==4.0.0` and
  `torch==2.4.1` (CPU) into `.venv`; they were declared in `requirements.txt`
  but absent.

### Decisions

- **Model selection uses the validation split, never the test split.** Choosing
  the champion by test macro-F1 would turn the test split into a selection
  signal, which the phase constraints forbid. Latency is a hardware property
  measured on test rows and carries no label information. Rule:
  `highest mean val.macro_f1 subject to mean p95 latency <= 25 ms`, with
  `accuracy` as tie-breaker; when nothing meets the budget the report records
  the lowest-p95 model and sets `selection.fallback_used = true`.
- **Inference runs with a fixed thread count (`tier1.inference_n_jobs = 1`);
  training keeps `n_jobs = -1`.** `RandomForestClassifier.predict_proba`
  parallelises *every* call, so a single-flow measurement with `n_jobs=-1`
  mostly measures worker start-up. On the synthetic smoke fixture, pinning
  moved RF median single-flow latency from 28.9 ms to 3.8 ms (p95 40.3 -> 10.4
  ms) with identical predictions. The setting is recorded in the report and
  stored in the saved estimator.
- **Hyper-parameters are tuned once per (task, family) with `config.seed`, then
  refit per seed.** Running the full search per seed would triple the budget;
  refitting the winning configuration for each of the three seeds still yields
  the required seed spread. Refits use the **train** split only (not
  train+val), because the validation split has already been used for selection.
- **Test is touched only after every task/family finished tuning.**
  `run_benchmark` runs Phase A (all studies, train/val only) then Phase B
  (final fits, metrics, timing, artifacts), so test metrics exist once per seed
  and are labelled "reported, not used for selection".
- **`accuracy_per_ms` is defined as test accuracy divided by median single-flow
  latency (ms)** and written into the JSON `definitions` block so the ratio is
  unambiguous.
- **Class weights, not resampling.** Each family uses balanced class weights
  computed from the training split (`class_weight` dict for RF, `sample_weight`
  for XGBoost, weighted cross-entropy for the MLP). No row is duplicated.
- **MLP early stopping uses the validation split** (the designated tuning
  split); the test split is never used for stopping.
- **Saved artifacts carry the served configuration**: the `.joblib` payload
  holds the estimator with `n_jobs` pinned to the inference value plus labels,
  feature names, seed and hyper-parameters; the `.pt` payload holds the state
  dict plus architecture, so later phases reload without guessing.

### Metrics

- **Not measured on real data.** `data/raw/` is still empty (only `.gitkeep`),
  so no parquet split exists and `reports/tier1_benchmark.json`,
  `reports/tier1_benchmark.md` and the confusion-matrix figures are **not**
  present for CICIDS2017 or CICIoT2023. Training cannot start without data, and
  per AGENTS.md rule 7 nothing was synthesised in its place.
- The only numbers this phase produced come from a **throw-away synthetic
  fixture** (600 rows, 6 features, 3 classes, 3 trials, 3 seeds) used to prove
  the code paths run. They are **not** dataset results and were deliberately
  written outside `reports/`. Observed there: all six task/family combinations
  completed, 18 runs -> 6 aggregates, 6 confusion-matrix PNGs, a markdown table
  with mean +/- std, and the rule selected the MLP for `binary`.
- Latency, throughput, model size, training time and macro-F1 for
  CICIDS2017/CICIoT2023: **not measured**.

### Open issues

- Datasets still absent: every dataset-dependent acceptance item (benchmark
  JSON, comparison table, confusion-matrix figures, recorded default model) is
  blocked until CSVs land in `data/raw/<dataset>/` and
  `make preprocess-<dataset>` runs.
- `tier1.model` in `configs/config.yaml` is still the Phase-0 placeholder
  (`random_forest`); once a real run exists it must be set to whatever
  `reports/tier1_benchmark.json` records as `chosen_default`. Nothing overrides
  it silently at runtime.
- The default search budget (20 trials / 600 s per task+family, 6 combinations)
  has never run against real data; wall-clock on CICIDS2017 (~2.8M flows, 78
  features) is **unknown**. If RF trials exhaust RAM, lower
  `tier1.random_forest.n_estimators_max` or run with `DEV_SAMPLE`.
- MLP throughput depends on `tier1.benchmark.torch_threads` (default 1); other
  values are not comparable across runs.
- The `destination_port` shortcut risk from Phase 2 is still not ablated, so
  benchmark scores must not be read as generalisation claims.

### Verification

- `python -m pytest -q` -> 110 passed (22 new in `tests/test_tier1.py`).
- `python -m ruff check src tests` -> All checks passed.
- `make test` and `make lint` -> exit 0 (2026-10-19).
- Synthetic fixture end to end through the CLI (`--tasks binary,multiclass
  --families random_forest,xgboost,mlp --seeds 42,43,44 --n-trials 3`) -> exit 0;
  wrote `tier1_benchmark.json` (tuning entries, 18 runs, 6 aggregates with
  mean/std, selection block, environment versions, git commit),
  `tier1_benchmark.md` and 6 confusion-matrix PNGs; all 18 saved models reload
  through `load_tier1_model`.
- Real-data path in this environment: `make tier1-benchmark` -> prints
  "feature list not found ... Run `make preprocess-cicids2017` first." and exits
  non-zero, leaving `reports/` without a benchmark artifact
  (stop-instead-of-fake behaviour holds).
---

## Phase 4 — Probability calibration and the confidence gate (2026-10-19)

### Done

- `src/tier1/calibrate.py` (new): fits a probability calibrator per benchmarked
  Tier-1 run on `gate.calibrator_fit_split` and evaluates it before/after with
  expected calibration error (ECE), the multiclass Brier score, log loss and a
  reliability diagram.
  - methods: `none` (identity), `isotonic` (monotone piecewise-constant per
    class), `sigmoid` (Platt scaling on the class score);
  - multiclass = one-vs-rest per class followed by row renormalisation (an
    approximation, stated in the report);
  - a class with a single label value in the fit split is left uncalibrated and
    recorded under `identity_classes` instead of fitting an arbitrary map;
  - artifacts `models/tier1/<dataset>_<task>_<family>_seed<seed>_calibrator.joblib`,
    `reports/calibration_report.json`, `reports/calibration_report.md` and
    `reports/figures/tier1_reliability_<task>_<family>.png`;
  - CLI `python -m src.tier1.calibrate --dataset ...` with task/family/seed and
    directory overrides.
- `src/gate/gate.py` (new): turns probabilities into the two gate scores
  (`max_probability`, predictive `entropy` in nats or bits) and applies the OR
  policy `escalate if max_prob < max_prob_threshold OR entropy >
  entropy_threshold`.
  - thresholds are **fitted** on `gate.threshold_fit_split` (`val`) by sweeping
    quantile levels: `max_prob_threshold = Q_t(max_prob)` and
    `entropy_threshold = Q_{1-t}(entropy)`, selecting the pair whose escalation
    rate lies in `[target_escalation_rate_min, target_escalation_rate_max]` and
    is closest to the band midpoint;
  - if no candidate reaches the band the run raises with the closest achievable
    rate in the message (no threshold is reported as if it had hit the target);
  - reports escalation rate, Tier-1-only accuracy, escalated accuracy, error
    capture rate, per-class escalation rates and the config placeholders side by
    side with the fitted values;
  - scores the zero-day holdout when present, which measures whether the gate
    escalates classes the Tier-1 model never saw;
  - artifacts `reports/gate_report.json`, `reports/gate_report.md`,
    `reports/figures/gate_sweep_<task>_<family>.png` and
    `reports/figures/gate_entropy_<task>_<family>.png`.
- `src/tier1/train.py`: added `trained_model_from_artifact`, `read_benchmark_runs`
  and `resolve_report_path`, so calibration and the gate reuse the benchmark's
  model artifacts instead of re-training.
- `src/config.py` + `configs/config.yaml`: `gate` gains
  `use_calibrated_probabilities`, `calibrator_fit_split`, `threshold_fit_split`,
  `grid_steps` and `entropy_base`; `eval` gains `calibration_bins`. The
  `max_prob_threshold` / `entropy_threshold` values stay PLACEHOLDERS.
- `Makefile`: `calibrate-cicids2017`, `calibrate-ciciot2023`, `gate-cicids2017`,
  `gate-ciciot2023`.
- `tests/conftest.py` (new): shared synthetic processed-split builder and a tiny
  benchmark runner used by the new test modules.
- `tests/test_calibrate.py` + `tests/test_gate.py`: 35 tests — hand-computed ECE,
  Brier and log loss, isotonic improvement on overconfident scores, identity
  handling for degenerate classes, artifact round-trip **and cross-process
  load**, the calibrator being independent of the test split, threshold search
  landing in band, the unreachable-band failure, deterministic thresholds,
  escalation/OR semantics, error-capture accounting, zero-day scoring, raw vs
  calibrated probability modes, missing-artifact exit codes and config
  validators.

### Decisions

- **The calibrator is fitted on the dedicated `calibration` split by default,
  not on validation.** Phase 2 created that split for exactly this purpose, but
  the architecture diagram in AGENTS.md says "calibrator fitted on the
  validation split only". Both readings are disjoint from train and test, so the
  choice is one config line (`gate.calibrator_fit_split: calibration | val`);
  the default follows the dedicated split, and the report records which split
  was used. Gate thresholds are always fitted on `val`.
- **The calibrator artifact is a plain dict, not the pickled dataclass.** The
  first end-to-end smoke run failed with
  `AttributeError: Can't get attribute 'ProbabilityCalibrator' on <module
  'src.gate.gate'>`: a class defined in a module that a CLI executes as
  `__main__` is pickled as `__main__.ProbabilityCalibrator`, so the artifact
  written by `make calibrate-*` could not be loaded by `make gate-*`. Fixed by
  storing `{"metadata": ..., "estimators": ...}` and rebuilding on load, plus a
  regression test that loads the artifact from a separate interpreter.
- **Model selection is not involved here: the gate is per run.** Every
  benchmarked (task, family, seed) gets its own calibrator and its own
  thresholds, so the report shows the spread instead of a single number. The
  default Tier-1 family still comes from the Phase-3 selection rule.
- **Test is scored, never fitted on.** Thresholds and calibrators are fitted on
  `val` / `calibration`; the test split is only scored with the frozen
  thresholds, and a test asserts that corrupting the test labels leaves both the
  calibrators and the thresholds bit-identical.
- **A threshold pair that misses the 5–15 % band is a failure, not a footnote.**
  `fit_thresholds` raises with the closest achievable rate, and the CLI exits 1.
- **The config placeholders are reported, not silently replaced.** Each gate
  record keeps a `placeholder_thresholds` block labelled "config placeholders,
  not FITTED thresholds", so the placeholder values can never be mistaken for
  calibrated ones.
- **Entropy unit is explicit** (`gate.entropy_base: natural | bits`); the
  placeholder `entropy_threshold: 1.0` is only meaningful once the unit is known,
  so the unit is recorded in every report.
- **Zero-day scoring is defined on the multiclass taxonomy.** Phase 2 removes
  whole multiclass classes; for the binary task those rows are ordinary
  `Attack` flows, so only the multiclass record measures unseen-class behaviour.
  This is stated in the gate report's `definitions`.
- **Multiclass calibration is an approximation** (per-class one-vs-rest, then
  renormalisation) and is labelled as such in the JSON `definitions`, so ECE
  gains are not over-read.

### Metrics

- **Not measured on real data.** `data/raw/` is still empty, so
  `reports/calibration_report.*`, `reports/gate_report.*` and the reliability /
  gate figures do **not** exist for CICIDS2017 or CICIoT2023. No ECE, Brier,
  log-loss, threshold or escalation rate for the real datasets has been
  measured.
- On the throw-away synthetic fixture (720 + 60 holdout rows, 4 features, 3
  classes, 2 seeds, all three families) the pipeline ran end to end and
  produced: calibration written for 12 runs, gate reports for 12 runs, and 12
  gate figures plus 6 reliability figures. Observed there, **not dataset
  results**: multiclass MLP seed 43 test ECE fell from 0.3980 to 0.1678, fit-split
  escalation rates landed at 0.056–0.139 (inside the 0.05–0.15 band), and the
  zero-day escalation rate ranged from 0.000 to 1.000 across runs depending on
  how far the fixture's synthetic holdout rows sit from the training
  distribution. Nothing from the fixture was copied into `reports/`.
- Real-data escalation rate, error-capture rate and the size of the Tier-2 load
  it implies: **not measured**.

### Open issues

- `reports/tier1_benchmark.json` does not exist yet, so `make calibrate-*` and
  `make gate-*` stop with "benchmark report not found ... Run
  `make tier1-benchmark DATASET=cicids2017` first." (exit 1) rather than
  producing anything.
- `gate.max_prob_threshold` / `gate.entropy_threshold` in `configs/config.yaml`
  are still Phase-0 placeholders; after a real run they must be replaced with
  the fitted values from `reports/gate_report.json`.
- `tier1.calibration` is a single global method; per-family calibration (for
  example isotonic for trees, temperature scaling for the MLP) is not supported.
- ECE depends on `eval.calibration_bins` (15); values from runs with different
  bin counts are not directly comparable.
- Sigmoid calibration emits a `DeprecationWarning` from scikit-learn 1.5.2's
  L-BFGS-B call under the installed SciPy 1.17. It is a third-party warning and
  was left unsuppressed; it may disappear with a newer pinned scikit-learn.
- The gate's zero-day measurement is only meaningful for the multiclass task
  (see Decisions) and requires `preprocess.zeroday_classes` to be set.

### Verification

- `python -m pytest` -> 145 passed (35 new), `python -m ruff check src tests` ->
  All checks passed; `make test` and `make lint` -> exit 0.
- Three-stage CLI smoke on the synthetic fixture (benchmark 12 runs ->
  calibrate 12 runs -> gate 12 runs) -> exit 0 at every stage; wrote
  `tier1_benchmark.json`, `calibration_report.json`, `gate_report.json` and
  their markdown tables plus 24 figures; every calibrator reloads in a fresh
  interpreter (regression test).
- Empty-data path: `make calibrate-cicids2017` and `make gate-cicids2017` each
  print the benchmark-missing message and exit non-zero, leaving `reports/` and
  `models/` without new artifacts.

---

## Phase 1–4 real-data verification attempt (2026-10-19) — BLOCKED

### Done

- Confirmed the checked-out branch is local `master` (4 commits ahead of
  `origin/main`); the working tree was clean before this entry.
- Ran `make test`: **145 passed**, 6 SciPy `disp`/`iprint` deprecation warnings,
  exit 0 (54.81 s).
- Ran `make lint`: Ruff reported all checks passed, exit 0.
- Reviewed `src/data/preprocess.py`, `src/tier1/train.py`,
  `src/tier1/calibrate.py` and `src/gate/gate.py` for leakage, selection and
  random seeds. Prioritised observations were reported in the session before
  this log edit: (1) the calibration default uses the dedicated calibration
  split while `AGENTS.md` says validation; (2) candidate selection uses p95
  latency measured on test rows (but does not use test labels); (3) duplicate
  removal includes the raw label despite being described as label-free. No
  unseeded stochastic operation was identified in the reviewed paths.
- Checked `data/raw/`: it contains only `.gitkeep`; neither
  `data/raw/cicids2017/` nor `data/raw/ciciot2023/` contains CSV files.

### Blocker and next action

- Real-data pipeline not run. `load`, EDA, preprocessing, Tier-1 benchmark,
  calibration, and gate were all stopped before execution because no real
  dataset is present. DEV_SAMPLE smoke and full-data runs are both **not
  measured**. No zero-day classes, model default, or fitted gate thresholds
  were selected or written; existing config values remain unchanged.
- To unblock CICIDS2017, download the **MachineLearningCVE** ZIP (the 8 daily
  CSV archive, approximately 450 MB) from the official UNB CIC page:
  <https://www.unb.ca/cic/datasets/ids-2017.html> (free registration), or use
  the mirror listed by `src/data/loader.py`:
  <http://205.174.165.80/CICDataset/CIC-IDS-2017/Dataset/MachineLearningCVE.zip>.
  Extract all eight `*.csv` files directly into `data/raw/cicids2017/`. The
  loader lists the expected capture-day filenames and records the dataset
  licence as CC BY 4.0; retain/cite the UNB CIC source.
- CICIoT2023 was also absent. It is optional for the CICIDS2017 run. If wanted,
  download the preprocessed CSV archive from the official UNB page
  <https://www.unb.ca/cic/datasets/iotdataset-2023.html>, or the all-parts
  Mendeley archive (DOI `10.17632/7zcswnmkfd`, approximately 8.6 GB) at
  <https://data.mendeley.com/datasets/7zcswnmkfd>, and place extracted CSVs in
  `data/raw/ciciot2023/`. Confirm source terms/licence when downloading; the
  loader documents CC BY 4.0 and citation of the UNB CIC IoT 2023 paper.

### Open issues

- Once CICIDS2017 CSVs are present, rerun the requested pipeline in order,
  first with `DEV_SAMPLE=<N>` for a smoke run, then on the full data. Derive
  zero-day choices from that dataset's measured EDA counts before preprocessing.
- Append measured Phase 1–4 verification results only after successful real
  runs. Then set `tier1.model` from the benchmark `chosen_default` and replace
  gate placeholders only with the fitted values in the gate report.

---

## Tier-1 explanations and ATT&CK lookup (2026-10-19) — PARTIAL

### Done

- Added `src/explain/shap_explainer.py` with cached SHAP `TreeExplainer` support
  for binary Random Forest / XGBoost models, top-k signed Attack contributions,
  absolute magnitudes, train-only percentile fitting, qualitative wording, and a
  configurable per-flow timing helper. Positive SHAP values are toward the
  model's `Attack` output; negative values are toward `Normal`. MLP and
  multiclass models are rejected rather than assigned an ambiguous direction.
- Added `configs/feature_dictionary.yaml`. Since no processed feature artifact
  exists, feature-specific meanings remain empty and the fallback is explicitly
  `TODO`; percentile words are derived from training rows when a feature list is
  available. No dataset-specific feature meanings or percentile cut points have
  been inferred.
- Added `src/explain/attack_lookup.py` and `configs/attack_lookup.yaml`. Draft
  candidates are recorded for DoS/DDoS (`T1498`, Network Denial of Service),
  PortScan/Recon (`T1046`, Network Service Discovery), and BruteForce (`T1110`,
  Brute Force). All taxonomy entries are marked
  `needs_human_verification: true`; candidate entries cite their MITRE ATT&CK
  technique pages. Empty candidate lists are intentional, not a claim that no
  technique applies.
- Added `retrieval_query` to combine protocol, port, explicitly supplied service
  name, and qualitative SHAP feature descriptions. Service names are not
  inferred from ports.
- Added `tests/test_explain.py` for deterministic Tree SHAP output shape,
  train-percentile wording, query construction, candidate verification flags,
  unsupported-model rejection, and the timing helper's output contract. These
  are unit tests with a small synthetic tree, not the project report's worked
  flows.
- Added SHAP and feature/lookup/timing settings to `configs/config.yaml` and its
  typed config model.

### Verification and limitations

- `make test` -> **151 passed**, 918 warnings, exit 0 (2026-10-19). Warnings
  include SHAP plotting-color deprecations and the existing scikit-learn/SciPy
  calibration deprecations.
- `make lint` -> all checks passed (2026-10-19).
- Environment repair: installed declared `shap==0.46.0` and restored declared
  `numpy==1.26.4`, `pandas==2.2.3`, and `pyarrow==17.0.0` in `.venv`. These are
  environment changes only; project dependency declarations were not changed.
- Actual Tier-1 SHAP per-flow overhead: **not measured**. There is no trained
  model artifact under `models/`, and the repository contains no project report
  with the specified normal HTTPS, SYN flood, and ambiguous SMB examples.
  Consequently, acceptance tests against those exact examples were not
  possible; no substitute flow values or real-model timing were fabricated.
- Feature-specific dictionary coverage is **not complete** until a real
  `models/<dataset>_features.json` is available and every listed feature has a
  reviewed meaning. The TODO fallback is deliberate.
- The ATT&CK mapping remains a draft and is not validated ground truth until a
  human reviews each label-to-technique association.

### Open issues

- Provide the report path or the three worked-example records and a fitted
  binary tree-model artifact to complete exact-example tests and measure
  per-flow overhead.
- After real preprocessing, populate and review `configs/feature_dictionary.yaml`
  for every model feature; fit its percentile cut points only on the training
  split.
- Human-review the ATT&CK candidates before using the lookup as Tier-2 mapping
  ground truth or publishing mapping accuracy.

---

## Local ATT&CK/CVE knowledge base and retrieval (2026-10-19)

### Done

- Downloaded `data/kb/enterprise-attack.json` from the official
  `mitre-attack/attack-stix-data` GitHub release (`v20.0`). Download date:
  2026-10-19. Verified file size **55,271,014 bytes** and SHA-256
  `81113ba98afa2928f3dcff62022539f7ce30c315c32e14422f11ff95ce534352` against
  the release asset metadata. Source record is in `data/kb/attack_source.json`.
- Added `src/rag/build_kb.py`: parses active ATT&CK `attack-pattern` objects,
  including sub-techniques; excludes revoked/deprecated objects; retains IDs,
  names, tactics, description, detection guidance and platforms; chunks source
  text with configured overlap and repeats identity/metadata in each chunk.
- Added the curator-owned `data/kb/cve_curated.csv` template with exactly three
  clearly marked example-placeholder rows. No CVE identifier or description was
  supplied from memory; example rows are excluded from the index.
- Added configurable Sentence Transformers embeddings and a normalized FAISS
  inner-product index under `models/kb_index/`, with passage metadata in
  `documents.jsonl`. Current encoder: `sentence-transformers/all-MiniLM-L6-v2`;
  switching is configurable through `rag.embedding_model`.
- Added `src/rag/retriever.py` with `retrieve(query, k=3)` dense retrieval and
  optional BM25+dense hybrid ranking. Results include text, technique/CVE ID,
  score and metadata.
- Added `data/kb/retrieval_eval.csv` with **60** SHAP-style query candidates.
  Expected technique IDs are validated against `configs/attack_lookup.yaml`;
  every row has `needs_review=true` because mappings and queries are unreviewed.
- Added `make kb-build` (builds index and runs evaluation) and `make kb-eval`.
  Evaluation JSON and Markdown are saved as `reports/retrieval_eval.json` and
  `.md`; reports include configuration, source version and Git provenance.
- `make kb-build` completed successfully: **706 unique technique IDs**, **1,133
  text chunks**, 384-dimensional vectors; no curated CVE documents were indexed.

### Measured retrieval evaluation (provisional; queries need human review)

Using the 60 currently unreviewed query rows and the real ATT&CK v20.0 index:

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Dense | 0.0333 | 0.1500 | 0.3667 | 0.1225 |
| Hybrid | 0.0000 | 0.1000 | 0.1500 | 0.0544 |

- Dense Recall@3 is **below 0.70** and is flagged in the report with suggested
  fixes. Hybrid is worse on this provisional evaluation; it is reported as
  measured, not hidden. Do not treat these metrics as validated retrieval
  quality until a human reviews the candidate labels and queries.
- `make test` -> **157 passed**, 918 warnings, exit 0. Warnings are third-party
  SHAP/scikit-learn deprecations.
- `make lint` -> all checks passed, exit 0.

### Open issues

- Human-review all retrieval evaluation rows and ATT&CK label mappings. Then
  rerun `make kb-eval`; expected technique IDs are provisional, not ground truth.
- Curate CVE records from cited authoritative sources before indexing them. The
  current CVE document count is zero by design.
- Dense and hybrid retrieval quality is currently poor against the unreviewed
  candidate set. Use the report's suggested fixes and rerun measurement after
  reviewing query/label validity; do not tune against test data later used for a
  final report.

---

## Tier-2 strict LLM explainer (2026-10-19) — IMPLEMENTED, REAL-MODEL RUN BLOCKED

### Done

- Added `src/tier2/llm_backend.py`: abstract `LLMBackend`, local Ollama
  `/api/generate` client, and deterministic `MockBackend`. Ollama model tag,
  temperature, token limit and timeout come from `configs/config.yaml`. Calls
  log prompt tokens, output tokens and latency; failed HTTP calls log estimated
  prompt tokens, zero output tokens and measured request latency.
- Added `src/tier2/prompt.py` with the requested prompt as version `prompt_v1`.
- Added `src/tier2/validate.py`: strict Pydantic JSON schema, 3–4 sentence
  explanation check, canonical technique ID/name validation against the built
  local ATT&CK passages (or source STIX bundle), retrieved-passage grounding
  warning, and flags for numeric explanation values absent from flow/SHAP input.
  Failed generation or validation retries up to the configured maximum of two
  retries, then returns `Needs Human Review` while retaining `tier1_verdict`.
- Every parsed Tier-2 result includes `prompt_version`; `Tier2Run` carries raw
  response(s), parsed response, model, attempt count, per-call telemetry and
  cache status. Result cache keys are SHA-256 of canonical flow JSON, prompt
  version and model tag. Raw and parsed runs can be saved to
  `reports/tier2_samples/` through `save_tier2_sample`.
- Added mock tests for valid JSON, malformed JSON and retries, a source-backed
  technique ID absent from the supplied test KB, timeout fallback, retrieval and
  numeric-value warnings, prompt provenance and cache hits.
- The existing `OutputRecord` schema was not changed: Tier-2's requested
  categorical confidence and response contract are represented in a separate
  validated Tier-2 result. The original nine-field final pipeline record
  remains intact until an end-to-end adapter is specified.

### Verification and real-model blocker

- `make test` -> **164 passed**, 918 third-party warnings, exit 0.
- `make lint` -> all checks passed, exit 0.
- Local Ollama probe at `http://localhost:11434/api/tags` -> connection refused;
  no local model tag or response was available. Real model used: **not
  measured**. Real per-call prompt/output token counts and latency: **not
  measured**. No raw/parsed real-model samples were saved.
- The repository has no report containing the three worked example flows, so
  those examples were not reconstructed or replaced with fabricated inputs.
  Mock tests are code-path tests only, not real flow explanations.

### Open issues

- Start Ollama and pull/configure a local model tag (for example the user-listed
  model names), then rerun the three report examples and save raw/parsed outputs
  under `reports/tier2_samples/`.
- Provide the report location or example flow, SHAP and passage inputs. The
  example-level acceptance and real-model latency measurement remain blocked.
- The returned Tier-2 structure is separate from `OutputRecord`; wiring it into
  the full pipeline requires an explicit policy for converting categorical
  confidence to the final record's numeric confidence without guessing.

---

## Demo and report draft (2026-10-19) — UI/DOCS IMPLEMENTED, RUN BLOCKED

### Done

- Added `app/demo.py` and `make demo`. The Streamlit app accepts CSV uploads,
  lets users select rows from the uploaded file, displays Tier-1 confidence and
  gate routing, and for escalations presents the report card, ATT&CK link,
  recommended action, retrieved evidence and SHAP contribution chart when those
  artifacts are available. A live escalation counter updates during processing.
- Cost savings are shown only after the user enters prompt/output token prices.
  The displayed all-flows baseline assumes one call per flow at the mean observed
  per-call token count; this assumption is labeled in the UI. Without a priced
  uncached LLM call, cost is reported as not estimated. No token prices are
  hard-coded.
- Built-in sample flows were not added because the repository's report examples
  and real datasets are absent. Users can choose sample rows from their uploaded
  CSV instead. When fitted artifacts are missing, the app displays the blocker
  and does not generate placeholder predictions.
- Added `reports/draft_report.md` with the requested sections, TODO markers for
  unsupported claims, and citations to existing report files for numeric results.
  The only metric table uses the provisional retrieval figures in
  `reports/retrieval_eval.json`, explicitly marked unreviewed.
- Added `reports/expectations_audit.md`. The original report is not present in
  this repository, so the audit covers only expectations discoverable in
  `AGENTS.md`, config and current result reports; it does not claim to enumerate
  the missing report's every statement.
- Rewrote `README.md` with clean-clone setup, official dataset and ATT&CK source
  instructions, available pipeline commands, demo/cascade commands, repository
  layout and a clear note that E1–E7 experiment targets are not yet implemented.

### Verification and limitations

- Streamlit `AppTest` rendered the landing state with no flow upload and no
  trained artifacts; no predictions were made.
- `make test` -> **168 passed**, 918 third-party warnings, exit 0.
- `make lint` -> all checks passed. `ruff check app` -> all checks passed.
- The UI cannot complete a cascade run here: `data/raw/` and `data/processed/`
  contain only `.gitkeep`; Tier-1 benchmark/gate reports and model artifacts are
  absent; Ollama is unavailable. Full upload-to-record behavior is therefore not
  measured.
- A clean clone can install the pinned software and follow documented data
  setup, but it cannot reproduce E1–E7: those Make targets/runners do not exist
  yet, and the requisite data, artifacts, human-reviewed mapping and local model
  must be supplied first. No Pareto figure or experimental values were added.

### Open issues

- Supply the original report if a complete expectation-by-expectation audit is
  required, plus the report's example CSV flows if they are to be offered as
  curated demo samples.
- Run `make demo` after downloading real data, creating benchmark/calibration/
  gate/model artifacts, building the KB and starting Ollama. Verify all UI
  outputs against the real records and `OutputRecord` schema.
- Implement and validate the E1–E7 experiment targets before claiming clean-clone
  reproduction of the full experiment suite.

---

## Full cascade orchestration (2026-10-19) — IMPLEMENTED, DATA RUN DEFERRED

### Done

- Added `src/pipeline/cascade.py` with batched Tier-1 inference, optional fitted
  probability calibration, fitted gate-profile selection from the gate report's
  validation sweep, and ordered per-flow outputs. Only gate-escalated rows enter
  the concurrent Tier-2 executor.
- Tier-1-only outputs use the static ATT&CK lookup when a multiclass label has a
  candidate, and explicitly disclose that draft tags require human verification.
  Tier-2 routes through SHAP, retrieval query construction, local retrieval,
  LLM validation and fallback handling.
- Every output passes `OutputRecord` and retains exactly its nine AGENTS.md
  fields. Categorical Tier-2 confidence is not converted to a guessed numeric
  scale; the canonical record retains the calibrated Tier-1 numeric confidence.
- Added iterator/streaming and batch APIs, vectorized Tier-1 batches, a
  configurable Tier-2 concurrency limit, and JSONL writing. Run stats include
  total/escalated flows, LLM attempts, cache hits, failed attempts, fallbacks,
  per-stage latency aggregates and prompt/output token totals; the configured
  destination defaults to `reports/run_stats.json`.
- Added `python -m src.cli run --input ... --gate-profile p10 --out ...`, plus a
  `run-cascade` Make target. Artifact loading requires the benchmark-selected
  model, fitted preprocessor, gate sweep and configured KB index; it does not
  invent thresholds or substitute unprocessed input features.
- Added synthetic routing integration tests for the described Normal, SYN-flood,
  and ambiguous-SMB scenarios. The tests assert routing, schema, static tagging,
  vectorized batches and counters; they are explicitly not the report's exact
  flow records.
- Made Tier-2 cache writes merge under a lock so concurrent escalated rows do
  not overwrite one another's cache entries.

### Verification and deferred acceptance runs

- `make test` -> **167 passed**, 918 third-party warnings, exit 0.
- `make lint` -> all checks passed, exit 0.
- CLI help was verified for `python -m src.cli run`.
- The report with the three original flow records is not present; exact report
  reproduction was not possible. `data/raw/` still lacks real flow data and
  there are no Tier-1 benchmark/model/preprocessor/gate artifacts.
- Per the user's request to run the full project after phases are complete, the
  10,000-flow mock run and the 200-flow real-model run are **deferred, not
  measured**. No `reports/run_stats.json` from a real project run or
  `reports/tier2_samples/` real-model outputs were generated.
- Local Ollama was previously probed at `http://localhost:11434/api/tags` and
  refused the connection. A real-model run still requires Ollama, a configured
  model, real flows, and fitted artifacts.

### Open issues / runtime constraints

- Current Tree SHAP support is limited to binary Random Forest/XGBoost. The
  artifact loader leaves the explainer unavailable for multiclass or MLP models;
  escalations then become explicit human-review fallbacks. Extend SHAP support
  or choose a supported model/task before claiming end-to-end Tier-2 coverage.
- The static lookup is keyed by unified multiclass labels. A binary `Attack`
  prediction alone does not identify an attack class, so it receives no static
  technique tag rather than a guessed one.
- Run the deferred acceptance checks after real data/model artifacts and Ollama
  are available; verify all emitted JSONL records against `OutputRecord` and
  inspect the generated `reports/run_stats.json`.

---

## Report-claim experiment suite E1–E7 (2026-10-19) — BLOCKED

### Availability check

- Read the project rules and current progress before checking artifacts.
- `data/raw/` contains only `.gitkeep`; `data/processed/` also contains only
  `.gitkeep`. No CICIDS2017/CICIoT2023 CSVs, processed test split, or zero-day
  holdout are available.
- No benchmark, calibration or gate JSON report is present in `reports/`; there
  are no Tier-1 model/preprocessor/calibrator artifacts under `models/tier1/`.
  The ATT&CK FAISS index exists, but `data/kb/cve_curated.csv` contains only
  example placeholders.
- Local Ollama at `http://localhost:11434/api/tags` is unavailable. The existing
  ATT&CK mapping and its 60 retrieval queries are marked for human review and
  cannot serve as validated mapping ground truth.
- Cost assumptions (GPU-hour price or per-token prices) are not configured.

### Decision

- E1–E7 empirical results are **not measured**. `reports/results.md` records the
  blocked status for each experiment. No experiment Make targets, metrics JSON,
  confidence intervals, Pareto figure, random-control results, ablation results,
  zero-day results, mapping accuracy or rater cases were generated from absent
  data. The existing provisional retrieval evaluation is not substituted for
  these experiments.
- E3's equal-cost random-escalation control is essential to the central claim;
  without it, confidence gating is **not established to beat random escalation**.
- To unblock: download CICIDS2017 MachineLearningCVE CSVs into
  `data/raw/cicids2017/` (official UNB source and eight-file instructions are in
  the earlier Phase 1–4 blocked entry above), run the real load/preprocess/
  benchmark/calibrate/gate pipeline, start Ollama, review `attack_lookup.yaml`,
  and configure cost assumptions. Then generate and execute E1–E7 against the
  held-out data and obey `eval.sample_cap` for LLM calls.
- Per the user's instruction to run the project after the phases are complete,
  the 10,000-flow mock and 200-flow real-model runs also remain deferred.

### Benchmark continuation note (2026-10-20)

- The first background benchmark process ended during the environment restart
  before it wrote `reports/tier1_benchmark.json`; only the first partial
  `cicids2017_binary_random_forest_seed42.joblib` artifact remained. It was not
  treated as a completed run or reported as a result.
- Restarted the configured `make tier1-benchmark DATASET=cicids2017` target. It
  is currently running; no benchmark metrics are measured until its report is
  written successfully. Do not start calibration/gate or use the partial model
  before then.

---

## CICIDS2017 download, full EDA, and preprocessing (2026-10-20)

### Source and loader correction

- User extracted the official CICIDS2017 `MachineLearningCSV.zip` contents under
  `data/raw/MachineLearningCVE/`. Its companion `MachineLearningCSV.md5` reports
  `4f83860afbf29cac8163854095bf6cf7`; the downloaded archive's computed MD5
  matched. A directory junction at `data/raw/cicids2017/` exposes the eight CSVs
  at the loader's configured dataset path without copying them.
- The raw web-attack labels contained the literal UTF-8 replacement character
  (`U+FFFD`) in place of the delimiter. Added a narrow label normalization to
  replace that observed separator with the existing ASCII hyphen spelling, plus
  a regression test. This maps the three affected labels to their already
  existing `WebAttack` entries; unknown labels still fail closed.
- `make load-cicids2017 DEV_SAMPLE=10000` completed after the normalization and
  saved the seeded sample. The earlier first attempt saved the parquet but then
  exited while printing the unnormalized replacement character to the Windows
  code page; no sampled statistics from that failed command were used.
- `make eda-cicids2017 DEV_SAMPLE=10000` completed as a smoke check. It is not
  used to select zero-day classes.

### Full-data measurements

- `make eda-cicids2017` completed on all **2,830,743 rows and 79 columns**. The
  full report and figures are in `reports/eda_cicids2017.md` and
  `reports/figures/`.
- Measured raw counts relevant to rare attack classes include `HEARTBLEED` 11,
  `WEB ATTACK - SQL INJECTION` 21, and `INFILTRATION` 36
  (`reports/eda_cicids2017.md`). After label unification and structural cleanup,
  measured rarest unified attack-class counts were `Other` 11 and
  `Infiltration` 36.
- Set `preprocess.zeroday_classes` to `[Other, Infiltration]` in config, based on
  those measured unified-class counts. The raw SQL Injection label maps to the
  shared `WebAttack` unified class, so it was not selected as a separate raw
  label holdout.
- `make preprocess-cicids2017` completed: 2,830,743 input rows; 308,381 exact
  duplicates removed; 8 constant columns dropped; 2,522,362 rows after
  structural cleaning; 47 zero-day rows held out; 70 features retained. The
  resulting train/validation/calibration/test split sizes are 1,513,389 /
  252,231 / 252,232 / 504,463, respectively. Artifacts are under
  `data/processed/` and `models/`; split summary is in `reports/split_summary.*`.
- `python -m pytest tests/test_loader.py -q` -> **41 passed** after the label
  normalization; `make lint` -> all checks passed.

### In progress / next step

- The full configured `make tier1-benchmark DATASET=cicids2017` is running. No
  benchmark results are recorded until it completes. Calibration and gate
  fitting must follow the completed benchmark; no model or thresholds have been
  selected or changed manually.

---

## Cascade run attempt (2026-10-20) — BLOCKED

- User requested an end-to-end project run. Rechecked `data/raw/`,
  `data/processed/`, `models/tier1/`, reports, and Ollama. Raw and processed
  directories contain only `.gitkeep`; the Tier-1 benchmark/model/preprocessor,
  calibration and gate reports are absent; Ollama is not responding at
  `localhost:11434`.
- Attempted `make run-cascade INPUT=flows.csv DATASET=cicids2017 GATE_PROFILE=p10
  OUT=out.jsonl`; it stopped with `input CSV does not exist: flows.csv` (exit 2).
  No output JSONL or run stats were created.
- To run, provide CICIDS2017 MachineLearningCVE CSVs in
  `data/raw/cicids2017/`, execute the load/EDA/preprocess/benchmark/calibrate/gate
  targets, configure/start Ollama with a local model, and provide a flow CSV at
  `flows.csv` (or pass the actual path). See the earlier data-download entry for
  the official UNB source and expected files.

---

## Project review and documentation pass (2026-11-14)

### Done

- Reviewed the whole repository (code, configs, tests, reports, on-disk data
  and model artifacts) to establish the current state.
- Added plain-language documentation under `docs/`: `README.md` (index) and
  `01_project_overview.md` … `15_glossary.md` covering architecture, setup,
  data pipeline, Tier 1, calibration/gate, SHAP and ATT&CK mapping, knowledge
  base/retrieval, Tier 2, cascade/CLI/demo, configuration reference, testing,
  experiments E1–E7, status/roadmap and a glossary. Every number cited there is
  copied from an existing report or this log, with its source named.
- Rewrote the top-level `README.md` in a standard structure (overview,
  features, status, structure, prerequisites, installation, data, end-to-end
  run, CLI/demo, output format, configuration, testing, docs, roadmap, rules,
  acknowledgements, license).
- No code, config or data was changed in this pass.

### Current state observed

- CICIDS2017 is present locally; full load/EDA/preprocess results exist (see
  the 2026-10-20 entry). The later "Cascade run attempt (2026-10-20)" entry's
  statement that raw/processed directories are empty no longer reflects the
  disk: `data/raw/`, `data/interim/` and `data/processed/` are populated.
- The Tier-1 benchmark started on 2026-10-20 is **not running** and did not
  finish: only `models/tier1/cicids2017_binary_random_forest_seed42.joblib` and
  `reports/figures/tier1_confusion_binary_random_forest.png` exist;
  `reports/tier1_benchmark.json` is absent. Tier-1, calibration and gate
  metrics remain **not measured**.
- Ollama at `http://localhost:11434` was not reachable.
- The 2026-10-20 real-data changes (`configs/config.yaml`,
  `src/data/loader.py`, `tests/test_loader.py`, this log,
  `reports/eda_cicids2017.md`, `reports/split_summary.*`) are still uncommitted.

### Issues found (verified by reading code/artifacts; not fixed)

1. `src/data/loader.py` drops the duplicated Fwd Header Length column under
   the name `fwd_header_length_1`, but `normalise_columns` yields
   `fwd_header_length.1`, so the duplicate survives into
   `models/cicids2017_features.json` (EDA: r = 1.0000). The unit test builds the
   column as `fwd_header_length_1`, so it does not catch this.
2. `run_benchmark` writes its report only at the end and has no resume, so an
   interrupted run loses all tuning and metrics.
3. `select_default_model` ranks binary and multiclass candidates together; the
   served task is therefore implicit. SHAP supports only binary RF/XGBoost and
   the static ATT&CK lookup only multiclass labels.
4. `llm.require_grounded_ids` is not read anywhere; an ATT&CK ID that exists in
   the KB but is absent from the retrieved passages only produces a warning,
   whereas AGENTS.md requires IDs to appear in the retrieved text.
5. The Tier-2 cache key hashes flow, prompt version and model only, not SHAP
   features or passages; E4 ablations or KB changes would reuse stale answers.
6. Processed splits contain only scaled features; the cascade expects raw
   feature columns, so there is no path yet to score the real test/zero-day
   split through the CLI.
7. Unused config keys: `rag.min_score`, `shap.background_samples`,
   `shap.max_display_features`, `eval.bootstrap_resamples`,
   `llm.require_grounded_ids`; `llm.backend: llamacpp` is accepted but not
   implemented; `tier1.model` and the gate thresholds are still placeholders.
8. Possible (not observed) risk: tied isotonic-calibrated probabilities could
   make the 5–15 % gate band unreachable.

### Verification

- `pytest` -> **169 passed** (third-party deprecation warnings only).
- `ruff check src tests app` -> All checks passed.

### Open issues / next steps

- Proposed roadmap (phases A–G) and decisions needed from the owner are in
  `docs/14_project_status_and_roadmap.md`.

---

## Research objectives from the literature review (2026-11-15)

### Done

- Read `data/Cascade_XID_Literature_Review.xlsx` (15 base papers + Notes
  sheet), parsed with the standard library only (no new dependency).
- Added `docs/16_research_objectives.md`: per-paper gap table, ten grouped gaps
  (G1–G10), eight primary objectives (O1–O8) with measurable success criteria,
  secondary objectives (S1–S4), out-of-scope items, an objective → experiment →
  code traceability table, and the workbook's corrections for the
  presentation.
- Linked the objectives from `README.md`, `docs/README.md` and the roadmap.

### Decisions

- O2 (calibrated confidence gating beats random escalation at equal rate, E3)
  is the central objective and has top priority.
- A criterion counts as satisfied once it is measured and honestly reported;
  negative results are reported, not hidden.
- Paper summaries are cited as the workbook states them; its Notes sheet
  marks Sr 1–3 and 6–12, 15 as not yet checked against the full papers.

### Objective status at this date

- Met: O1.1, O5.1, O5.3 (unit tests), O6.1, O7.2, O7.3.
- Not met / not measured: all others. Known blockers: interrupted Tier-1
  benchmark (O1–O3), unenforced `llm.require_grounded_ids` (O4.2), Tier-2
  cache key (O5.4), Ollama not set up (O3, O7.1).

### Verification

- Documentation only; no code changed. Relative links checked.

---

## Literature-review workbook objectives, top base papers, path privacy fix (2026-11-15)

Objectives advanced: O7 (privacy / reproducibility of committed artifacts);
documentation for all objectives.

### Done

- `data/Cascade_XID_Literature_Review.xlsx`: added column I *"Cascade-XID
  Objectives Addressed"* mapping each of the 15 papers to objectives O1–O8 /
  S1–S4. The *Notes* sheet gained section D (objectives legend) and section E
  (top 8 base papers). The workbook XML was edited directly, so the existing
  formatting (banded rows, frozen panes, filters) is preserved. It opens
  correctly in Excel. Metadata contains no personal information
  (creator `openpyxl`).
- `docs/16_research_objectives.md`: added a ranked **top 8 base papers** table
  (Sr 6 HuntGPT, 11 FrugalGPT, 1 CICIDS2017, 7 Explainable NIDS with LLMs,
  8 eX-NIDS, 5 LENS-XAI, 12 KLAGE, 15 LLM-CTI vulnerabilities), with next in
  line Sr 4 and Sr 14.
- **Privacy fix:** `src/rag/build_kb.py` and `src/rag/retriever.py` wrote
  absolute local paths (including the Windows account name) into
  `data/kb/attack_source.json` and `reports/retrieval_eval.json`. Both now use
  a `_display_path` helper that writes project-relative paths, matching
  `src/tier1/train.py`. The two committed JSON files were sanitised to
  relative paths (no other field changed). Added regression tests in
  `tests/test_rag.py`.
- A sensitive-data scan of all tracked files found no credentials, tokens,
  emails or `.env` files.

### Decisions

- From now on, every change is committed and pushed to `origin/master` after a
  sensitive-data scan (owner's instruction, 2026-11-15).
- Earlier commits on GitHub still contain the old absolute paths in their
  history. Rewriting published history needs a force-push and was not done
  without explicit approval.

### Verification

- `ruff check src tests app` -> All checks passed.
- `pytest` -> **172 passed** (3 new path-privacy tests), third-party warnings only.

## Research continuation, Phase A (2026-11-28)

### Done
- Rebuilt CICIDS2017 splits from raw CSV after verifying and removing the duplicate header. Prior fitted models are stale.
- Added atomic per-study and per-fit benchmark checkpoints, input fingerprint checks, validation latency, predicted-class multiclass Tree SHAP, evidence-aware caching, strict grounding retries, processed parquet input and deterministic flow-ID tie breaking.
- Applied retrieval score filtering, removed two unused SHAP options and the unsupported backend setting. Gate reports use the configured bootstrap budget for escalation-rate intervals.

### Decisions
- Serve the validation-selected multiclass RF or XGBoost. Both expose class-specific Tree SHAP and preserve attack-family information for lookup and retrieval. MLP and binary runs remain benchmark comparisons.
- Tune on a seeded, stratified 50,000-row training subset, retaining full validation and full final training. Persist completed studies and final fits. An interrupted in-progress fit restarts.
- GitHub master contains all of main plus the research history. Continue on master.

### Metrics
- 2,830,743 raw rows, 308,381 duplicates removed, 69 model features. Train 1,513,389, validation 252,231, calibration 252,232, test 504,463, zero-day 47. These are complete counts. See reports/split_summary.json.
- Baseline 172 tests passed and lint passed. Model performance and Tier-2 quality not measured in this phase.

### Open issues
- Production-path validation awaits real fitted artifacts. The split report records the pre-change HEAD because preprocessing ran before the repair commit.
- Ollama was installed. Started the server and requested the configured model. Verified hardware is an RTX 3050 laptop GPU with 6144 MiB. No price was supplied.

### Verification
- Reproduce with make preprocess-cicids2017, make test and make lint.
- Post-change suite 176 passed. Both make lint and git diff --check passed. The path and credential scan of added lines returned no matches.

## Retrieval evaluation and local backend checkpoint (2026-11-28)

### Done
- Rebuilt the index including one OpenSSL-sourced CVE entry. Generated attack_lookup_review.csv and retrieval_query_review.csv under reports with blank review fields.
- Compared dense and hybrid rankings plus a variant of each that keeps one result per identifier from the top 20 candidates. Stratified the original 60 queries by source label with seed 42. Only development results selected the variant.
- Downloaded the configured llama3.1:8b tag and verified local generation. Added optional per-flow sample export and seeded Ollama generation. Raw samples and benchmark checkpoints are excluded from git.

### Decisions
- Use the existing query wording unchanged. Source labels only stratify the split. They must never stand in for a model prediction.
- Keep monetary cost unmeasured until a price is supplied. Keep the served retrieval settings separate from this provisional comparison.

### Metrics
- The index contains 1,134 chunks, 706 unique technique IDs and one CVE. See data/kb/attack_source.json.
- Dense retrieval with technique deduplication won on development Recall@3 (7/30, bootstrap 95% CI 0.10 to 0.40). Held-out Recall@3 was 4/30 (0.0333 to 0.2667), below the project threshold. See reports/retrieval_eval.json for configurations and row indices.
- Local backend connectivity probe returned OK, 12 input tokens, 2 output tokens, server-reported duration 0.783 s. Single warm call, no interval. Real-flow LLM quality not measured at this checkpoint.

### Open issues
- Query and ATT&CK review outstanding. The historical evaluation exposed whole-pool aggregate results. This split is provisional and alternate embedding models and chunk sizes have not been evaluated.
- First Tier-1 attempt stopped at XGBoost allocation failure. The resumed process reused the RF tuning checkpoint and completed binary XGBoost tuning.

### Verification
- make kb-build, make test (176 passed), make lint. Reproduce the selection scripts with make select-model and make select-gate after their source reports exist.

## Resumed research execution (2026-11-28)

### Done
- Found 17 completed final fits and resumed the outstanding multiclass MLP fit. The supervised follow-up workflow uses the benchmark-selected model, a port ablation and calibration and gating on the served task.
- Verified a CLI-created preprocessor could not load in a fresh Python process. Corrected the CLI module identity and reserialized the existing fitted preprocessor without changing its learned parameters or the split data. Verified a fresh interpreter can load it.
- Added E1-E7 evaluation entry points, port ablation, processed sample and mock throughput options, bootstrap tests and a development-only embedding comparison. Raw outputs and human case material remain local.
- Prices and reviewed feature meanings are unavailable. The owner confirmed a reviewer can return the blank sheets. No completed decisions have been received.

### Decisions
- Tier-2 Likely Benign maps to Normal. Likely Malicious retains the original predicted attack family if available. Needs Human Review flags a binary alert and counts as abstention for exact multiclass accuracy.
- Compare original retry-enabled arms plus an equal-attempt counterfactual in E3 using the first real response for each routed flow. Measure actual tokens separately. Monetary cost is not measured.
- Additional embedding comparisons use development rows only. Preserve the held-out retrieval result already reported.

### Metrics
- Full suite at this checkpoint: 178 passed. E6 accuracy not measured; see reports/e6.json. Remaining runs require fitted artifacts.

### Open issues
- Blinded human ratings and mapping adjudication outstanding. No currency price supplied.

### Verification
- make test and make lint; fresh-interpreter preprocessor load; make e6.

## Evaluation protocol freeze (2026-11-28)

### Done
- Wired the original development winner (dense retrieval, one passage per identifier within a 20-candidate pool) into serving before running held-out flows. The same implementation serves and evaluates the diversity policy.
- Added a served-seed recall and macro-F1 bootstrap summary target, batch-response latency instrumentation, token Pareto reporting, and a blinded-rater agreement target with scoring instructions.
### Decisions
- Batch latency measures time to ordered records becoming ready and weights each batch by its flow count. The token frontier uses actual generation telemetry. Human agreement uses ordinal, linearly weighted kappa.
### Metrics
- 179 unit and integration tests passed. Human scores not measured.
### Open issues
- Awaiting completion of final training and downstream runs. The BGE comparison uses development queries only.
### Verification
- make test and make lint. The regression test covers ranking several passages for the same technique.

## Phase B benchmark results (2026-11-28)

### Done
- Completed 18 full-training fits, spanning both tasks, all three families and three configured seeds. Generated six confusion figures. Promoted the multiclass XGBoost family from chosen_default through make select-model. Wrote individual class recall and confidence intervals for the served seed.
### Decisions
- Select only on the validation metric and validation-row latency within the multiclass tree candidates. Intervals are row bootstrap intervals conditional on this dataset and fitted seed. The table separately reports seed-to-seed variation.
### Metrics
- Three-seed mean multiclass test macro-F1 was 0.96933 for XGBoost, 0.87486 for RF, and 0.73421 for MLP. Mean XGBoost p95 single-flow latency was 0.523 ms. See reports/tier1_benchmark.json and its Markdown companion.
- Served seed 42 test macro-F1 was 0.96933 (95% CI 0.96512 to 0.97343). Recall was 0.97692 for Botnet/Mirai (390 cases), 0.98368 for WebAttack (429 cases) and 0.99891 for BruteForce (1,831 cases). See reports/tier1_class_results.json for all classes and intervals.
### Open issues
- Port ablation refit in progress. Model weights and paths to local accounts are excluded from publication. Timing measurements reflect this laptop, including concurrent development workloads.
### Verification
- make tier1-benchmark DATASET=cicids2017; make select-model; make tier1-class-results. Confirmed all 18 run records and all six confusion figures. Suite 179 passed; make lint passed.

## Phase B closure and Phase C measurements (2026-11-29)

### Done
- Refit the selected XGBoost configuration on all training rows after removing destination_port. Fitted isotonic calibration on calibration rows and thresholds on validation rows. Promoted gate settings using the recorded hashes and measured values.
### Decisions
- Compare the two port conditions on the same full test rows and bootstrap their paired macro-F1 difference. Report p05 and p15 as observed even when they slightly miss their nominal rates.
### Metrics
- With minus without port macro-F1 was 0.00250 (95% CI 0.00060 to 0.00443). See reports/port_ablation.json.
- Raw versus calibrated test ECE 0.0007245 versus 0.0001699, Brier 0.0017164 versus 0.0014705, log loss 0.0049009 versus 0.0037941. See reports/calibration_report.json.
- p10 escalated 50,318 of 504,463 test flows (9.97%; CI 9.89% to 10.05%) and captured 433 of 436 errors (99.31%; CI 98.39% to 100%). On the 47 zero-day flows, 14 of 36 Infiltration and 11 of 11 Other escalated (combined 25/47, bootstrap CI 40.4% to 68.1%). See reports/gate_report.json.
### Open issues
- The 47-flow holdout limits unseen-class inference. These figures measure the gate's routing, before downstream LLM decisions.
### Verification
- make port-ablation; python -m src.tier1.calibrate --dataset cicids2017 --tasks multiclass --families xgboost --seeds 42; python -m src.gate.gate with the same options; make select-gate. Suite 179 passed and lint passed.

## Phase D comparison and Phase E real-model checkpoint (2026-11-29)

### Done
- Compared local BGE-small-en-v1.5 with two chunk sizes on the frozen development queries. Scored and audited the seeded 200-flow real-LLM run. Resumed the interrupted zero-day run from its local cache after restarting Ollama.
### Decisions
- Retain the original development winner. Keep the prompt fixed after viewing held-out outcomes. Keep all raw responses and flow records local.
### Metrics
- BGE development Recall@3 was 4/30 with 150-token chunks and 0/30 with 300-token chunks; the selected MiniLM diversity policy scored 7/30. See reports/retrieval_embedding_dev.json and reports/retrieval_eval.json. Human review remains outstanding.
- 14/200 escalated, 40 calls, 40 JSON objects, 13/14 retries and 13/14 fallbacks (95% bootstrap CI 78.6% to 100%). All 13 final rejected outputs failed both the explanation and technique fields. No accepted record emitted an ID; grounded-ID rate not measured. Mean and p95 latency in reports/tier2_reliability.json. Total 122,436 input tokens, 4,419 output tokens and 596.9 s.
### Open issues
- Full evaluation sample, ablations and human ratings remain pending. JSON parsing alone substantially overstates useful output validity.
### Verification
- make kb-compare EMBEDDING_PATH=models/retrieval_candidates/bge-small-en-v1.5 "CHUNK_SIZES=150 300"; python -m src.cli run --processed --concurrency 1 --input data/processed/cicids2017_test.parquet --sample-size 200 --out reports/private_runs/real200.jsonl --stats reports/run_stats_real200.json --samples-dir reports/tier2_samples/real200; make tier2-reliability. make test and make lint passed.

## E3 full-test routing arm (2026-11-29)

### Done
- Compared the frozen p10 gate and a seed-42 uniform draw without replacement on identical test flows. Saved the stratified E3 sample privately for the downstream real-generation arms.
### Decisions
- Condition the paired capture interval on observed errors and the seeded control. Separate the routing endpoint from end-to-end correction and token cost.
### Metrics
- Each arm escalated 50,318 of 504,463. Among 436 Tier-1 errors, gate captured 433 and random captured 46. Difference 0.88761 (paired 95% CI 0.85774 to 0.91514). reports/e3_error_capture.json.
### Open issues
- Final cascade quality at equal attempt count is pending. Monetary cost is not measured.
### Verification
- make e3-error-capture. Latest full suite 179 passed; lint passed.

## E5 closure and real-LLM pilot quality (2026-11-29)

### Done
- Finished the interrupted zero-day run using original real generations from the local cache. Validated output schema, exact flow ID coverage and counts against the complete 47-row holdout. Audited the real200 pilot against labels joined by stable ID.
### Decisions
- Report reviewed alerts separately from malicious classifications. The 200-flow pilot is separate from the configured evaluation sample. Local response caches allow resumption; telemetry on a resumed run counts only its new calls.
### Metrics
- Among the 47 zero-day flows, 25 escalated; all 25 ended in validation fallback to Needs Human Review. Zero emitted Likely Malicious. Fourteen outputs were cache hits and the remaining 11 used 33 new real calls. See reports/e5.json and reports/run_stats_zeroday.json.
- In the 200-flow pilot Tier 1 made zero errors. The final cascade had 192 correct binary and 187 correct exact multiclass classifications. Binary macro-F1 declined from 1.0000 to 0.9350 (paired 95% CI for the change -0.1137 to -0.0269). See reports/tier2_reliability.json.
### Open issues
- No mapping review, human ratings or monetary prices available. Full profile, ablation and end-to-end quality experiments continue.
### Verification
- make tier2-reliability; make e5 uses the completed local CLI records when available. make lint passed, latest full suite 179 passed.

## Mock throughput and real-sample restart (2026-11-30)

### Done
- Validated all 10,000 JSONL records from the mock throughput run. Corrected a cache write failure path and added a regression test. Preserved the original measured counters. The 2,000-flow real evaluation was interrupted after 27 escalated samples had been written. Restarted the local model server and resumed using the evidence-keyed cache; the previous partial JSONL remains local.
- Added a label-blind exact-token matching sensitivity analysis for E3, a paired multiclass interval that counts abstentions, and an E7 export with separate private sheets.
### Decisions
- Report the normal random control and the token-matched subset separately. Matching actual input/output token totals and route count conditions on response length and does not establish equal elapsed GPU time.
### Metrics
- Mock: 10,000 flows in 110.79 seconds (90.26 flows/s), 1,019 escalations, 1 fallback. The log recorded 1,019 mock calls. The original aggregate recorded 1,018 because Windows denied the cache replace after one completed call. Real LLM throughput is reported separately. See reports/run_stats_mock10000.json.
### Open issues
- The real 2,000-flow sample, additional generated arms and human review remain outstanding.
### Verification
- Validated all 10,000 records with OutputRecord.model_validate_json. Previous full suite 182 passed; make lint passed. Reproduce with python -m src.cli run --processed --concurrency 1 --mock-throughput --sample-size 10000 --input data/processed/cicids2017_test.parquet --out reports/private_runs/mock10000.jsonl --stats reports/run_stats_mock10000.json.

## E4 validator replay on the real pilot (2026-11-30)

### Done
- Replayed first responses on the 200 previously evaluated flows and compared paired decisions with the served outputs. Updated the experiment report, draft and README. E4 now rejects missing per-flow telemetry before pairing evidence and uses retrieved passage text and metadata to check ID support.
### Decisions
- Count human review as a binary alert under the same pilot scoring rule. Inspect IDs in raw fields even when the generated field has the wrong JSON type. Textual grounding cannot establish mapping correctness.
### Metrics
- First-response binary macro-F1 0.9581, served 0.9350. Paired served-minus-first difference -0.0231 (95% bootstrap CI -0.0527 to 0.0000). Both flagged all 34 attacks. Benign alerts increased from five to eight. All ten non-null first-response technique fields contained IDs in retrieved evidence. See reports/e4_validator_pilot.json.
### Open issues
- The 2,000-flow frozen run and full ablations are in progress. Human rating, mapping review and monetary pricing remain outstanding or unavailable.
### Verification
- Reproduce with make e4-validator-pilot using the preserved private 200-flow records and original Tier-2 samples. Full suite 182 passed and make lint passed.

## O5 reliability denominators and O7 clean-checkout check (2026-11-30)

### Done
- Audited malformed JSON, explanation-number warnings and unsupported technique IDs using saved outputs. Added a flow-bootstrap resource extrapolation for the E3 always-on subsample and removed stale status text from the report draft.
- A fresh GitHub clone exposed a missing required notebooks directory. Added its empty Git placeholder.
### Decisions
- Count numeric warnings among accepted generated explanations. A rejected response never reaches that numeric check. Extrapolate attempts and tokens by resampling complete flows including their retries.
### Metrics
- Pilot: 0/40 returned outputs were malformed or non-object JSON; 0/1 accepted explanations had a numeric-value warning. Both empirical 95% bootstrap intervals are [0, 0]; the latter denominator is one. No validated technique IDs were emitted, so unsupported-ID rate is not measured. See reports/tier2_reliability.json.
### Open issues
- Clean-clone reproduction of full training and all LLM generations is not measured. The larger local evaluation is running. No monetary price is available.
### Verification
- make tier2-reliability, make lint and make test (182 passed). Before adding the directory placeholder, the fresh clone passed 181 tests and failed the notebooks directory assertion. A clean replay of the published benchmark summary matched all metric fields; the active gate configuration and generating commit had changed.

## O7 clean checkout and pilot resource intervals (2026-11-30)

### Done
- Verified a second fresh GitHub checkout after the missing directory fix. Recomputed the Tier-1 class summary from its published confusion counts. Added per-class recall to the results and corrected the dedicated E5 interval citation.
- Added make experiment-summary to render completed frozen-sample arms into the research reports while preserving authored text. Updated the historical roadmap and expectations audit.
### Decisions
- Reused installed Python dependencies for the clean-checkout check. Compared numeric fields and recorded configuration and commit differences separately. For pilot resource intervals, bootstrap complete flows, including their retries and zero-cost Tier-1 rows.
### Metrics
- At commit 654bc68, clean checkout lint passed, 182 tests passed, and all published class summary metrics matched. See reports/clean_checkout.json.
- Real 200-flow pilot normalized to 1,000 flows: 612,180 input tokens (95% CI 336,035 to 941,122) and 22,095 output tokens (12,181 to 33,684). See reports/tier2_reliability.json.
### Open issues
- Fresh environment installation, raw-data retraining and independent replay of every generation remain unmeasured. The larger frozen run and full profile comparisons are pending.
### Verification
- Fresh clone: git clone --branch master --single-branch the project repository, then python -m pytest, python -m ruff check src tests, python -m src.eval.benchmark_summary in the clone. Compare the result to the published JSON excluding config and git_commit. In the active checkout make tier2-reliability, make experiment-summary, make lint and make test passed (183 tests).

## Phase E runtime provenance during the frozen evaluation (2026-11-30)

### Done
- Captured the loaded model digest, quantization, context, Ollama version and GPU type while the local test evaluation was generating responses.
### Decisions
- Report only model and hardware properties needed for reproduction. Do not attribute the current model digest retrospectively to earlier runs.
### Metrics
- Ollama 0.31.1, 8.0B Q4_K_M, 4,096-token context, 4,234,600,775 bytes of the loaded allocation on GPU. GPU has 6,144 MiB of memory. See reports/ollama_runtime.json.
### Open issues
- Larger-sample classification, generation reliability and cost comparisons await completed records.
### Verification
- make ollama-runtime with the configured model loaded, make lint, make test (183 passed). Snapshot read from the running backend and GPU driver.

## E3 gate and calibration variants (2026-12-01)

### Done
- Ran the nine combinations of no calibration, isotonic and sigmoid with confidence, entropy and their union. Added an offline Make target and escalation-rate figure. Reused the same routing evaluation in E3.
- A Windows restart interrupted the frozen real-model run and its queue. Restarted Ollama and resumed on the same 2,000 stratified flows from the original response cache.
### Decisions
- Fit calibrators and routing thresholds on their designated calibration and validation splits. Evaluate against the existing frozen test sample. Keep the routing results distinct from the generated equal-cost comparison.
### Metrics
- All nine variants captured both Tier-1 errors in the frozen sample. The observed 95% percentile bootstrap interval for each 2/2 result is [100%, 100%] and reflects the limited observed support. Escalation ranged from 9.90% to 10.70%. Per-variant escalation intervals are in reports/e3_gate_ablations.json.
### Open issues
- With two observed errors, this test sample cannot distinguish the nine routing variants by error capture. The real-model queue is still running, including the generated equal-cost comparison.
### Verification
- make e3-gate-ablations, make experiment-figures, make test (183 passed) and make lint.

## E2 latency reporting with resumed inference (2026-12-01)

### Done
- Added a replay estimate that uses the original backend durations preserved for cached responses. Kept actual batch latency and cache hit counts in the report.
### Decisions
- Add stored retry and generation durations only for cache hits and only in the sequential evaluation path. Weight batches by their flow count. This estimate includes cache lookup overhead and does not capture changes in backend warmth or contention.
### Metrics
- Real p05/p10/p15 coverage and latency are not measured yet. The experiment runs after the shared frozen sample.
### Open issues
- Profile data and a token-cost Pareto comparison await completed generations. Monetary cost remains unmeasured.
### Verification
- make test (184 passed), make lint and regression coverage for batch weighting and cache time accounting. Reproduce measured profiles with make e2 after the real sample completes.

## Review dashboard and versioned prompt study (2026-12-01)

### Done
- Built a Streamlit dashboard for measured results, benchmark, research evidence, system status, recorded replay and live analysis. Live analysis accepts bounded CSV uploads and can demonstrate both routes on a reproducibly selected validation pair. Both modes export validated JSON and CSV.
- Added compact prompt v2 using Ollama JSON Schema constraints. The independent strict validator and evidence-grounding checks still run on every generation. Added an explanation-first policy that preserves the Tier-1 verdict while exposing the Tier-2 verdict and review state.
- Added the presentation review report, PPT replacement table, Windows launch instructions and walkthrough. Resumed the original frozen queue after a Windows restart using its compatible cache.
### Decisions
- Keep frozen test settings on prompt v1 and the original override policy. Default the live dashboard to prompt v2 and explanation first based on the observed non-test results. The review walkthrough pair is selected by route and is illustrative.
- Prioritize the full frozen sample and matched routing comparison. The E3 always-on secondary arm uses 48 seeded flows and E4 uses 30 seeded p10 routes shared across its ablations. Both reductions are recorded in config.
### Metrics
- On eight calibration routes, validation acceptance rose from 1/8 to 7/8 (paired 95% CI +25 to +100 pp). On eight validation routes it rose from 2/8 to 8/8 (paired 95% CI +50 to +100 pp). Validation input tokens fell from 61,906 to 16,127. Each override policy introduced three binary alert errors and corrected none on the eight validation routes. Evidence in reports/prompt_comparison.json.
### Open issues
- Independent ATT&CK, retrieval and E7 reviews are outstanding. Full frozen generation, matched-cost routing and ablation aggregate reports depend on completion of the local queue.
### Verification
- make compare-prompts, make experiment-figures, make review-report and make lint. Exercised Overview, Benchmark, Research evidence, Recorded evaluation, CSV export and the mobile viewport in Edge. A real live validation pair returned one direct and one Ollama-scored result and both exported records passed OutputRecord.

## Final demo compatibility and early blinded review (2026-12-01)

### Done
- Verified live and recorded workflows in Edge. Accepted genuine CICIDS2017 CSV headers using the project loader's duplicate-column handling. Fixed a stale Streamlit export when a different recording is selected, and added a regression test.
- Saved validated compact-prompt validation records for offline replay. Prepared two independent rating sheets with genuine frozen-run evidence.
### Decisions
- The live walkthrough prefers a direct benign decision and an attack-class escalation from a seeded validation pool. This is an illustration. The early E7 review holds a fixed 1,000-flow prefix and selects cases among its completed routes; the full E7 export remains separate.
### Metrics
- All 12 compact-prompt IDs were supported by retrieved evidence, and 0 of 15 accepted compact answers warned about extra numeric values. Human-reviewed correctness remains unmeasured.
- Exported 50 cases from 108 escalated rows within the fixed prefix. Both rating files contain identical cases and all rating fields are blank. See reports/e7_review_export.json.
### Open issues
- Independent rating, mapping and retrieval confirmations remain outstanding. The full frozen queue and secondary generated arms continue locally.
### Verification
- make e7-review-export, make review-report, make lint and make test (190 passed). Edge checked genuine CSV upload, live Ollama output and evidence, recorded compact replay, correct export record counts and mobile layout.

## Paired error accounting and offline preflight (2026-12-01)

### Done
- Added paired Tier-1 error corrections and newly introduced errors to the reliability audit, experiment arms and review handout.
- Tested the dashboard with an unreachable local Ollama endpoint. Replay stayed available, and live inference returned Tier 1 plus a validated fallback for the routed flow. The explanation-first policy retained the Tier-1 decision.
### Decisions
- Count human review as an alert for binary evaluation and as an abstention for exact multiclass evaluation. Keep original generations and resumed timing evidence distinct.
### Metrics
- On the real 200-flow pilot, the override policy corrected 0 binary and 0 exact multiclass Tier-1 errors. It introduced 8 binary and 13 exact multiclass errors. See reports/tier2_reliability.json.
### Open issues
- The full frozen test and subsequent generated experiments require local inference to finish.
### Verification
- make tier2-reliability, make review-report, make lint and make test (191 passed). Windows browser and isolated offline backend checks passed.

## Review reproducibility from GitHub (2026-12-01)

### Done
- Cloned the pushed master branch into a fresh directory. Verified that processed test data were absent and rebuilt the presentation handout from aggregate JSON.
### Decisions
- Used the existing Python 3.11 virtual environment so the check tests the source and reports independently of the trained local artifacts.
### Metrics
- All 191 tests and lint passed on commit 0f74312. The regenerated review handout matched byte-for-byte. See reports/review_clean_checkout.json.
### Open issues
- Fresh dependency installation, refitting from raw data and reproducing all LLM generations independently were not measured.
### Verification
- From a clean checkout run python -m pytest, python -m ruff check src tests app, python -m src.eval.review_report, and git diff --exit-code -- reports/review_report.md.

## Equal-attempt resource protocol for E2 and E3 (2026-12-01)

### Done
- Set a one-attempt limit uniformly across E2 gate profiles and across E3 routing policies. Added replay of matching first responses from the existing cache. Replays revalidate the first response and preserve its original telemetry.
### Decisions
- Keep the frozen F and E1 override runs on the original retry policy. E2 and E3 record their one-attempt execution config. E3 compares the same count of escalations and backend-attempt budgets, with a separate exact input/output-token replay comparison.
### Metrics
- The E2 and E3 generated results are not measured yet. Existing error-capture evidence and all original served-policy studies are unchanged.
### Open issues
- The new run still needs fresh responses for uncached flows. No monetary rate has been supplied.
### Verification
- make lint and make test passed (192 tests), including first-response replay coverage where the first rejection is followed by a successful retry. Restarted the existing Streamlit process after extending the config schema.

## Phase F frozen-sample cascade (2026-12-01)

### Done
- Completed and schema-validated the seeded test sample on the local model.
### Decisions
- Original generation tokens include responses recovered from cache. Elapsed time and live backend calls describe the resumed run.
### Metrics
- 2000 flows, 214 escalations, 181/214 fallbacks (bootstrap 95% CI 0.7990654205607477 to 0.8925233644859814), 576 original attempts. Evidence in reports/run_stats.json and reports/tier2_reliability_full.json.
### Open issues
- Paired variants and human ratings are separate experiments.
### Verification
- python -m src.cli run --processed --concurrency 1 --input data/processed/cicids2017_test.parquet --sample-size 2000 --out reports/private_runs/test_sample_review_resume.jsonl --stats reports/run_stats.json --samples-dir reports/tier2_samples/test_sample
- make test and make lint passed.

## E1 frozen evaluation (2026-12-01)

### Done
- Evaluated the study on 2000 frozen flows. Evidence in reports/e1.json and reports/results.md.
### Decisions
- Human review counts as a binary alert and a multiclass abstention. Original tokens and resumed timings describe different aspects of resource use.
### Metrics
- full macro-F1 0.8947327682959867. Paired difference from Tier 1 (bootstrap 95% CI -0.11970234602589973 to -0.08784268991968382).
### Open issues
- Independent human review remains outstanding. Monetary prices are unavailable.
### Verification
- make e1, make experiment-summary, make experiment-figures, make test and make lint.

## E7 frozen evaluation (2026-12-01)

### Done
- Evaluated the study on 2000 frozen flows. Evidence in reports/e7.json and reports/results.md.
### Decisions
- Human review counts as a binary alert and a multiclass abstention. Original tokens and resumed timings describe different aspects of resource use.
### Metrics
- full macro-F1 0.8947327682959867. Paired difference from Tier 1 (bootstrap 95% CI -0.11970234602589973 to -0.08784268991968382).
### Open issues
- Independent human review remains outstanding. Monetary prices are unavailable.
### Verification
- make e7, make experiment-summary, make experiment-figures, make test and make lint.

## E3 frozen evaluation (2026-12-01)

### Done
- Evaluated the study on 2000 frozen flows. Evidence in reports/e3.json and reports/results.md.
### Decisions
- Human review counts as a binary alert and a multiclass abstention. Original tokens and resumed timings describe different aspects of resource use.
### Metrics
- full macro-F1 0.8947327682959867. Paired difference from Tier 1 (bootstrap 95% CI -0.11970234602589973 to -0.08784268991968382).
- random macro-F1 0.8935761647626055. Paired difference from Tier 1 (bootstrap 95% CI -0.12224633772272761 to -0.08797648464519561).
- always_on_random_subsample macro-F1 0.9708891647758894. Paired difference from Tier 1 (bootstrap 95% CI -0.03660548264873198 to -0.018935992249394063).
### Open issues
- Independent human review remains outstanding. Monetary prices are unavailable.
### Verification
- make e3, make experiment-summary, make experiment-figures, make test and make lint.

## Security Operations Center dashboard (2026-12-01)

### Done
- Redesigned Streamlit with Overview, Traffic Analysis, Threat Investigation, Research Analytics, System Architecture, and Export. Added interactive traffic filters, confusion matrices, calibration, research comparisons and stage inspection.
- Built a five-case recorded walkthrough from the frozen test sample and compact-prompt validation trial. Live CSV and validation-sample analysis continue through the fitted cascade. Route and decision filters apply to validated CSV and JSON exports.
### Decisions
- Keep artifact-derived aggregate metrics separate from illustrative cases. Retain original record fields and show case provenance in the workspace. Display entropy as not measured where the original recording omitted it.
### Metrics
- The Overview read 504,463 test flows, 85,572 attack-label predictions, 99.91% accuracy and 0.9693 macro-F1 from the served benchmark confusion matrix and metrics. Full-test p10 escalation was 9.97%. The frozen 2,000-flow audit recorded 181 human-review fallbacks among 214 escalations.
### Open issues
- Per-flow replay with complete SHAP and passages requires the original local recordings. Exported JSON or JSONL can replay the validated records on another machine.
### Verification
- make test and make lint passed. Edge verified all workspaces, the curated five-case replay, evidence tabs, filters, filtered CSV/JSON, genuine JSONL import, live Ollama inference, genuine CICIDS2017 upload, invalid CSV handling and the mobile layout. An isolated unreachable Ollama endpoint preserved recorded mode and triggered the real live fallback path.

## E2 frozen evaluation (2026-12-01)

### Done
- Evaluated the study on 2000 frozen flows. Evidence in reports/e2.json and reports/results.md.
### Decisions
- Human review counts as a binary alert and a multiclass abstention. Original tokens and resumed timings describe different aspects of resource use.
### Metrics
- p05 macro-F1 0.9642757503793575. Paired difference from Tier 1 (bootstrap 95% CI -0.044831841549076344 to -0.02418639853100655).
- p10 macro-F1 0.8947327682959867. Paired difference from Tier 1 (bootstrap 95% CI -0.11970234602589973 to -0.08784268991968382).
- p15 macro-F1 0.8511555147611412. Paired difference from Tier 1 (bootstrap 95% CI -0.16597473405422095 to -0.12984135254895893).
### Open issues
- Independent human review remains outstanding. Monetary prices are unavailable.
### Verification
- make e2, make experiment-summary, make experiment-figures, make test and make lint.

## Portable examiner replay and live startup hardening (2026-12-01)

### Done
- Added a versioned replay package carrying validated analyst records, case provenance and saved investigation evidence. Export preserves the standard CSV and JSON formats. Research Analytics now distinguishes recorded batch latency from the serial replay estimate and shows the observed final detection change.
- Fixed a live startup memory failure seen during E4. The same training-only feature percentiles are now computed one Parquet column at a time. The UI also reports memory exhaustion and leaves the recorded workspace available.
### Decisions
- Imported packages supply individual case evidence. Aggregate measurements continue to come from the local experiment reports. The review package stays in the ignored private runs directory.
### Verification
- make test passed with 195 tests and make lint passed. The regression suite checks percentile equivalence and validated package round trips.
- Edge exported five genuine cases with three saved SHAP sets. Reimported the file at mobile width on an isolated server using empty report and model paths and an unreachable Ollama endpoint. The app rejected a malformed package. Live Edge verification passed for the two-flow walkthrough, real Ollama, navigation, JSON export, invalid CSV and genuine CICIDS2017 upload after the memory fix.

## E4 frozen evaluation (2026-12-01)

### Done
- Evaluated the study on 2000 frozen flows. Evidence in reports/e4.json and reports/results.md.
### Decisions
- Human review counts as a binary alert and a multiclass abstention. Original tokens and resumed timings describe different aspects of resource use.
### Metrics
- full macro-F1 0.985164182321727. Paired difference from Tier 1 (bootstrap 95% CI -0.02021175449112214 to -0.006834042378144537).
- no_shap macro-F1 0.9920547726318698. Paired difference from Tier 1 (bootstrap 95% CI -0.01164298784548545 to -0.0009171982939377655).
- no_rag macro-F1 0.9946214871588006. Paired difference from Tier 1 (bootstrap 95% CI -0.00894385441466679 to 0.00171464259420645).
- neither macro-F1 0.9928286495450674. Paired difference from Tier 1 (bootstrap 95% CI -0.011896391589828166 to -3.91448434892305E-05).
### Open issues
- Independent human review remains outstanding. Monetary prices are unavailable.
### Verification
- make e4, make experiment-summary, make experiment-figures, make test and make lint.

## Final submission audit (2026-12-01)

### Done
- Reconciled the dashboard's published metrics, tables and chart inputs with the benchmark, calibration, gate, reliability and E2–E5 JSON artifacts. Added a regression test covering the Overview and Research Analytics.
- Generated the submission report, three-seed comparison table, per-class results, confusion matrices, routing and quality figure, and architecture diagram. Reviewed the 15-slide source deck and prepared measured replacements, the examiner walkthrough, and viva answers.
- Updated the research objective scorecard and corrected current documentation about split counts, the 69 fitted features, model selection, gate fitting, Tier-2 grounding, and both dashboard modes.

### Decisions
- Preserve the original frozen policy results and document the default explanation-first live mode separately. This audit used the published experiment outputs with fresh live and recorded integration checks.
- Keep datasets, fitted classifiers, per-flow traces, replay exports, human rating sheets and the source PPT local. Publish aggregate JSON, reports and figures.

### Metrics
- Served multiclass XGBoost scored 99.91% accuracy and 0.9693 macro-F1 (95% CI 0.9651 to 0.9734) on 504,463 test flows. The p10 gate routed 9.97% and captured 433/436 errors, versus 46/436 for equal-count random routing. The paired capture improvement 95% CI was 85.77 to 91.51 percentage points.
- On 2,000 frozen flows, binary macro-F1 changed from 0.9982 to 0.8947 with the original override. The paired change 95% CI was −0.1197 to −0.0878. At 214 attempts each, the gated-minus-random final binary macro-F1 difference had a 95% CI of −0.0193 to +0.0206.

### Open issues
- Reviewed ATT&CK mapping accuracy and independent explanation ratings are unmeasured. The provisional retrieval result was below target. Exact token-matched final quality, monetary cost, clean refitting and cross-dataset generalization remain unmeasured.
- The slide update guide is ready to apply to the original deck.

### Verification
- `make submission-report`, `make test` (196 passed), and `make lint` passed. Edge verified the real Ollama path, normal and attack flows, genuine CSV upload, invalid input handling, recorded walkthrough, filtered exports and mobile layout. The portable replay also worked on a separate server without model or report artifacts.
- Checked staged and tracked contents for credential signatures and private artifact paths. The checked-in retrieval files are derived from the public ATT&CK and cited CVE corpus.

## Data Science presentation study guide (2026-12-01)

### Done
- Added eight linked lessons covering the problem, approach, implementation, analyst workflow, tool choices, outcomes, theory and three-member division of work.

### Decisions
- Use the published seed-42 confusion matrix to teach precision and recall. Assign proposed responsibilities by source file and data handoff so each presenter owns a data science technique.

### Metrics
- The worked Botnet/Mirai example uses 381 true positives, 9 false negatives and 167 false positives from the measured benchmark. This documentation phase introduced no new experimental measurements.

### Open issues
- The lessons retain the existing limits on independently reviewed mappings, human usefulness and cross-dataset performance.

### Verification
- Checked the lesson index, relative file links and worked confusion-matrix counts. `make test` passed with 196 tests, and `make lint` passed.
