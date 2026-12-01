# 2. Architecture

This page shows how the pieces fit together: the code modules, the order the
steps run in, and which files each step reads and writes.

## 2.1 End-to-end flow

```
┌────────────────────────────── OFFLINE (build once) ──────────────────────────────┐
│                                                                                  │
│  data/raw/cicids2017/*.csv                                                       │
│        │  make load-cicids2017          (src/data/loader.py)                     │
│        ▼                                                                         │
│  data/interim/cicids2017.parquet                                                 │
│        │  make eda-cicids2017           (src/data/eda.py)  ──► reports/eda_*.md  │
│        │  make preprocess-cicids2017    (src/data/preprocess.py)                 │
│        ▼                                                                         │
│  data/processed/cicids2017_{train,val,calibration,test}.parquet                  │
│  data/processed/cicids2017_zeroday_test.parquet                                  │
│  models/cicids2017_{preprocessor.joblib,features.json,class_weights.json}        │
│        │  make tier1-benchmark          (src/tier1/train.py)                     │
│        ▼                                                                         │
│  models/tier1/<ds>_<task>_<family>_seed<N>.joblib|.pt                            │
│  reports/tier1_benchmark.{json,md}  (includes the chosen default model)          │
│        │  make calibrate-cicids2017     (src/tier1/calibrate.py)                 │
│        ▼                                                                         │
│  models/tier1/..._calibrator.joblib, reports/calibration_report.{json,md}        │
│        │  make gate-cicids2017          (src/gate/gate.py)                       │
│        ▼                                                                         │
│  reports/gate_report.{json,md}  (fitted thresholds + full sweep)                 │
│                                                                                  │
│  data/kb/enterprise-attack.json (MITRE ATT&CK v20.0 STIX bundle)                 │
│        │  make kb-build                 (src/rag/build_kb.py)                    │
│        ▼                                                                         │
│  models/kb_index/{faiss.index,documents.jsonl}, reports/retrieval_eval.{json,md} │
└──────────────────────────────────────────────────────────────────────────────────┘

┌────────────────────────────── ONLINE (per run) ──────────────────────────────────┐
│                                                                                  │
│  flows.csv ──► python -m src.cli run  /  make run-cascade  /  make demo          │
│                 (src/pipeline/cascade.py)                                        │
│     for each batch of flows:                                                     │
│       1. preprocessor.transform      (train-fitted imputer + scaler)             │
│       2. model.predict_proba          Tier 1                                     │
│       3. calibrator.calibrate         (optional, on by default)                  │
│       4. gate: max-prob / entropy     escalate_mask                              │
│       5a. not escalated ──► Tier-1 OutputRecord (+ static ATT&CK candidate)      │
│       5b. escalated     ──► SHAP ─► retrieval query ─► FAISS top-k               │
│                              ─► prompt ─► local LLM ─► validate (≤2 retries)     │
│                              ─► Tier-2 OutputRecord (or "Needs Human Review")    │
│                                                                                  │
│  ──► out.jsonl (one OutputRecord per flow) + reports/run_stats.json              │
└──────────────────────────────────────────────────────────────────────────────────┘
```

## 2.2 Code modules

| Path | Responsibility | Key public objects |
| --- | --- | --- |
| `src/config.py` | Loads and validates `configs/config.yaml` with pydantic; resolves paths from the project root | `load_config`, `Config`, `ensure_directories`, `PROJECT_ROOT` |
| `src/schema.py` | The final 9-field output contract | `OutputRecord` |
| `src/data/loader.py` | Reads raw CSVs, fixes dataset quirks, writes interim parquet | `load_cicids2017`, `load_ciciot2023`, `normalise_columns`, `DataNotFoundError` |
| `src/data/eda.py` | Exploratory data analysis report and figures | `run_eda` |
| `src/data/preprocess.py` | Cleaning, label unification, zero-day holdout, stratified split, train-only scaling, class weights | `run_preprocessing`, `FittedPreprocessor`, `split_dataset`, … |
| `src/tier1/train.py` | Optuna tuning, final fits, metrics, latency, model selection, benchmark report | `run_benchmark`, `TrainedModel`, `TorchMLP`, `select_default_model`, `load_tier1_model` |
| `src/tier1/calibrate.py` | Isotonic / sigmoid probability calibration and ECE/Brier/log-loss | `fit_calibrator`, `ProbabilityCalibrator`, `run_calibration` |
| `src/gate/gate.py` | Uncertainty scores, escalation rule, threshold fitting, gate report | `uncertainty_scores`, `escalate_mask`, `fit_thresholds`, `run_gate` |
| `src/explain/shap_explainer.py` | Tree SHAP for binary RF/XGBoost, percentile wording, retrieval query | `Tier1TreeExplainer`, `fit_training_percentiles`, `retrieval_query` |
| `src/explain/attack_lookup.py` | Static label → ATT&CK candidate table | `load_attack_lookup`, `lookup_attack_candidates` |
| `src/rag/build_kb.py` | Parses the ATT&CK STIX bundle (+ curated CVEs), chunks, embeds, builds FAISS | `parse_attack_bundle`, `build_index` |
| `src/rag/retriever.py` | Dense and BM25+dense hybrid search; retrieval evaluation | `KnowledgeRetriever`, `retrieve`, `evaluate_retrieval` |
| `src/tier2/llm_backend.py` | LLM interface, Ollama HTTP client, deterministic mock | `LLMBackend`, `OllamaBackend`, `MockBackend` |
| `src/tier2/prompt.py` | Versioned prompt template (`prompt_v1`) | `build_prompt`, `PROMPT_VERSION` |
| `src/tier2/validate.py` | Strict JSON schema, grounding checks, retries, cache, fallback | `Tier2Explainer`, `validate_answer`, `Tier2Answer` |
| `src/pipeline/cascade.py` | End-to-end orchestration, batching, concurrency, run stats | `CascadePipeline`, `load_cascade_from_artifacts`, `read_csv_rows` |
| `src/cli.py` | `python -m src.cli run …` | `main` |
| `app/demo.py` | Streamlit analyst-review UI | `main` |
| `src/eval/` | Planned home for E1–E7 metrics / bootstrap / figures | *empty — not implemented yet* |

## 2.3 Who depends on whom

```
config.py ◄──────────────────────── every module
schema.py ◄── pipeline/cascade.py
data/loader.py ◄── data/eda.py, data/preprocess.py, pipeline/cascade.py (normalise_columns)
data/preprocess.py ◄── tier1/train.py (FLOW_ID_COLUMN, split files)
tier1/train.py ◄── tier1/calibrate.py, gate/gate.py, explain/shap_explainer.py, pipeline/cascade.py
tier1/calibrate.py ◄── gate/gate.py, pipeline/cascade.py
gate/gate.py ◄── pipeline/cascade.py
explain/* ◄── pipeline/cascade.py
rag/retriever.py ◄── pipeline/cascade.py
tier2/* ◄── pipeline/cascade.py
pipeline/cascade.py ◄── cli.py, app/demo.py
```

## 2.4 The data splits and what each one is allowed to do

This is the single most important design rule (AGENTS.md rule 2).

| Split | Share | Used to… | Never used to… |
| --- | ---: | --- | --- |
| `train` | 60 % | fit models, the imputer, the scaler, class weights, SHAP background, percentile cut points | — |
| `val` | 10 % | Optuna objective, MLP early stopping, model selection, **gate thresholds** | fit model weights |
| `calibration` | 10 % | fit the probability calibrator (default `gate.calibrator_fit_split: calibration`) | train the model |
| `test` | 20 % | report final numbers **once** | tune, select, stop early, or set thresholds |
| `zeroday_test` | held-out classes | measure how the gate treats never-seen attack classes | anything during training |

Note: `AGENTS.md` says the calibrator is fitted "on the validation split only".
The code defaults to the dedicated `calibration` split instead; both are
disjoint from train and test. The choice is one config line and is recorded in
every calibration report (decision logged in `docs/PROGRESS.md`, Phase 4).

## 2.5 Artifact map

| Artifact | Written by | Read by | Committed to git? |
| --- | --- | --- | --- |
| `data/raw/<dataset>/*.csv` | you (download) | loader | no |
| `data/interim/<dataset>.parquet` | loader | EDA, preprocess | no |
| `data/processed/<dataset>_*.parquet` | preprocess | train, calibrate, gate, cascade | no |
| `models/<dataset>_preprocessor.joblib` | preprocess | cascade | no |
| `models/<dataset>_features.json` | preprocess | train | no |
| `models/<dataset>_class_weights.json` | preprocess | train | no |
| `models/tier1/*.joblib` / `*.pt` | train | calibrate, gate, cascade | no |
| `models/tier1/*_calibrator.joblib` | calibrate | gate, cascade | no |
| `models/kb_index/faiss.index`, `documents.jsonl` | kb-build | retriever | yes (KB artefacts were committed in `b685741`) |
| `models/tier2_cache.json` | Tier 2 | Tier 2 | no |
| `reports/*.json`, `reports/*.md` | each step | humans, later steps | yes |
| `reports/figures/*.png` | each step | humans | no (git-ignored) |

## 2.6 Design principles

1. **One config file.** Every script reads `configs/config.yaml` via
   `src.config.load_config`; no paths, seeds or thresholds are hard-coded.
2. **Every step is a Make target.** See the table in
   [03_setup_and_installation.md](03_setup_and_installation.md#make-targets).
3. **Fail loudly instead of faking.** Missing data, missing artifacts or an
   unreachable LLM produce an actionable error and a non-zero exit code —
   never placeholder results.
4. **Provenance everywhere.** Reports record the config, seed and git commit.
5. **Schema-validated output.** Every emitted record passes `OutputRecord`.
