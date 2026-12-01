# Cascade-XID

**A confidence-gated, two-tier, explainable intrusion detection system (research prototype).**

A fast classical model scores every network flow. Only the flows it is unsure
about are escalated to a second tier that explains them with SHAP, MITRE
ATT&CK passages retrieved from a local index, and a **local, open-weight LLM**.
The result for each flow is a validated record with a classification, a
plain-English explanation, an ATT&CK technique and a recommended action.

> ⚠️ Research prototype — **not** a production IDS. Results that have not been
> measured are reported as **not measured**; see [Project status](#project-status).

---

## Table of contents

- [How it works](#how-it-works)
- [Research objectives](#research-objectives)
- [Key features](#key-features)
- [Project status](#project-status)
- [Repository structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Getting the data](#getting-the-data)
- [Running the pipeline end to end](#running-the-pipeline-end-to-end)
- [Scoring flows: CLI and demo](#scoring-flows-cli-and-demo)
- [Output format](#output-format)
- [Configuration](#configuration)
- [Testing and linting](#testing-and-linting)
- [Documentation](#documentation)
- [Roadmap](#roadmap)
- [Contributing rules](#contributing-rules)
- [Data sources and acknowledgements](#data-sources-and-acknowledgements)
- [License](#license)

---

## How it works

```
network flows (CSV)
      │
      ▼
┌──────────────────────────────┐
│ Tier 1: RF / XGBoost / MLP   │  scores every flow (fast)
│ + probability calibration    │
└──────────────┬───────────────┘
               │ class probabilities
               ▼
┌──────────────────────────────┐   escalate if  max-prob < threshold
│ Confidence gate              │            or  entropy  > threshold
└───────┬──────────────┬───────┘   (thresholds fitted on validation; target 5–15 %)
        │ confident    │ uncertain
        ▼              ▼
  Tier-1 record   ┌──────────────────────────────────────────────┐
                  │ Tier 2                                       │
                  │ 1. SHAP: top features behind the score       │
                  │ 2. FAISS retrieval over MITRE ATT&CK v20.0   │
                  │ 3. Local LLM (Ollama, default llama3.1:8b)   │
                  │ 4. Strict validation, ≤2 retries, fallback   │
                  └──────────────────────┬───────────────────────┘
                                         ▼
                         OutputRecord per flow → JSONL + run stats
```

| Stage | Module | Make target |
| --- | --- | --- |
| Load raw CSVs, fix dataset quirks | `src/data/loader.py` | `load-cicids2017` |
| Exploratory data analysis | `src/data/eda.py` | `eda-cicids2017` |
| Clean, unify labels, zero-day holdout, 60/10/10/20 split, train-only scaling | `src/data/preprocess.py` | `preprocess-cicids2017` |
| Tune (Optuna), benchmark and select Tier-1 model | `src/tier1/train.py` | `tier1-benchmark` |
| Probability calibration | `src/tier1/calibrate.py` | `calibrate-cicids2017` |
| Fit confidence-gate thresholds | `src/gate/gate.py` | `gate-cicids2017` |
| Build ATT&CK knowledge base + FAISS index | `src/rag/build_kb.py` | `kb-build` |
| SHAP, retrieval, LLM, validation | `src/explain`, `src/rag`, `src/tier2` | — |
| End-to-end cascade | `src/pipeline/cascade.py`, `src/cli.py` | `run-cascade` |
| Analyst review UI | `app/demo.py` | `demo` |

## Research objectives

Derived from the limitations of 15 base papers (see
[docs/16_research_objectives.md](docs/16_research_objectives.md)):

| # | Objective |
| --- | --- |
| O1 | Leak-free, reproducible, latency-aware fast detection (Tier 1) |
| O2 | Calibrated, confidence-gated escalation that beats random escalation at equal cost *(central)* |
| O3 | Quantified LLM cost/latency savings vs. LLM-on-every-flow |
| O4 | Grounded, ATT&CK-mapped, plain-language explanations (SHAP + RAG) |
| O5 | Reliable, validated LLM output with safe fallback |
| O6 | Measured behaviour on unseen (zero-day) attack classes |
| O7 | Fully local, private and reproducible system |
| O8 | Human evaluation of explanation usefulness |

## Key features

- **Leak-free protocol** — train fits, validation tunes and sets thresholds, a
  dedicated calibration split fits the calibrator, test is reported once.
- **Zero-day simulation** — rare classes (`Other`/Heartbleed, `Infiltration`)
  are removed from all training data and scored separately.
- **Benchmarked Tier 1** — RF, XGBoost and a PyTorch MLP on binary and
  multiclass tasks, 3 seeds, latency-constrained selection on validation.
- **Fitted, not guessed, gate thresholds** with a full sweep and named
  operating points (`p05`, `p10`, `p15`).
- **Grounded LLM output** — strict JSON schema; ATT&CK IDs must exist in the
  local MITRE bundle; bounded retries; safe `Needs Human Review` fallback.
- **Fully local** — open-weight LLM via Ollama; no data leaves the machine.
- **Reproducible** — one YAML config, fixed seed 42, pinned dependencies,
  every step a Make target, reports carry config and git commit.

## Review dashboard

Launch from PowerShell with `.\.venv\Scripts\python.exe -m streamlit run app/demo.py --server.address 127.0.0.1 --server.port 8501` or run `make demo`. Open **http://127.0.0.1:8501**.

The dashboard includes Overview, Traffic Analysis, Threat Investigation, Research Analytics, System Architecture, and Export. It supports live CSV or validation-sample inference and a curated five-case recorded walkthrough. Recorded aggregate reports work from a clean checkout. Per-flow replay uses genuine local evaluation files or an exported replay package with saved evidence. Live scoring requires the fitted local artifacts. The live walkthrough defaults to the compact prompt and explanation-first decision policy. Historical experiments retain the configuration recorded in their reports.

For an offline review, choose **Traffic Analysis → Recorded demonstration → Curated walkthrough**. The Export workspace can save a replay package with the five cases and their available evidence.

[Submission results and figures](reports/submission.md) · [Objective scorecard](docs/16_research_objectives.md#166-traceability-objective--experiment--code--status) · [PPT updates](docs/18_ppt_update_guide.md) · [Demo guide](docs/17_review_guide.md) · [Viva questions](docs/19_viva.md)

## Final results

The seeded CICIDS2017 split uses 69 features and 504,463 test flows, with a separate 47-flow unseen-class holdout. The served multiclass XGBoost scored 99.91% accuracy and 0.9693 macro-F1. The calibrated p10 gate routed 9.97% and captured 433 of 436 Tier-1 errors, versus 46 with random routing at the same count.

On the frozen 2,000-flow run, the original override reduced binary macro-F1 from 0.9982 to 0.8947 and fell back on 181 of 214 escalations. Equal-attempt final quality was inconclusive. Exact token matching, reviewed ATT&CK accuracy, independent usefulness ratings, and cross-dataset performance remain unmeasured. [Submission results](reports/submission.md).

## Repository structure

```
.
├── AGENTS.md                 # binding working agreement (architecture, output contract, rules)
├── Makefile                  # every reproducible step
├── configs/
│   ├── config.yaml           # single source of truth for all settings
│   ├── label_map.yaml        # raw labels → 10-class taxonomy + binary
│   ├── attack_lookup.yaml    # draft class → ATT&CK candidates (needs human review)
│   └── feature_dictionary.yaml
├── data/
│   ├── raw/                  # downloaded CSVs (git-ignored)
│   ├── interim/              # loaded parquet (git-ignored)
│   ├── processed/            # train/val/calibration/test/zero-day parquet (git-ignored)
│   └── kb/                   # ATT&CK bundle + source record, CVE template, retrieval eval set
├── models/                   # preprocessor, Tier-1 models, calibrators, kb_index/
├── src/
│   ├── config.py, schema.py, cli.py
│   ├── data/                 # loader, eda, preprocess
│   ├── tier1/                # train (benchmark), calibrate
│   ├── gate/                 # gate
│   ├── explain/              # shap_explainer, attack_lookup
│   ├── rag/                  # build_kb, retriever
│   ├── tier2/                # llm_backend, prompt, validate
│   ├── pipeline/             # cascade
│   └── eval/                 # (planned) E1–E7
├── app/demo.py               # Streamlit UI
├── reports/                  # JSON/Markdown reports, figures/
├── tests/                    # pytest suite
└── docs/                     # detailed documentation + PROGRESS.md log
```

## Prerequisites

- **Python 3.11** (dependencies are pinned for it)
- **GNU Make** (on Windows: run from Git Bash; MinGW/MSYS2 `make` works)
- ~3 GB free disk for CICIDS2017 raw + processed data; 16 GB RAM recommended
- Optional: **[Ollama](https://ollama.com)** for real Tier-2 runs

## Installation

```bash
git clone <repo-url> cascade-xid && cd cascade-xid
make setup        # creates .venv, installs requirements-dev.txt, creates directories, validates config
make test         # run the test suite
make lint         # ruff
```

Without Make:

```bash
py -3.11 -m venv .venv                       # Linux/macOS: python3.11 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt   # Linux/macOS: .venv/bin/python
```

For Tier 2: install Ollama, then `ollama pull llama3.1:8b` and check
`curl http://localhost:11434/api/tags`.

## Getting the data

**CICIDS2017** (required) — register at the official
[UNB CIC IDS 2017 page](https://www.unb.ca/cic/datasets/ids-2017.html),
download `MachineLearningCSV.zip`, verify it with the provided `.md5`, and
extract the eight CSVs into `data/raw/cicids2017/`.

**MITRE ATT&CK** — already included as `data/kb/enterprise-attack.json`
(v20.0; checksum in `data/kb/attack_source.json`). To re-download:

```bash
curl -L "https://github.com/mitre-attack/attack-stix-data/releases/download/v20.0/enterprise-attack.json" \
     -o data/kb/enterprise-attack.json
```

**CICIoT2023** (optional) — see the
[official page](https://www.unb.ca/cic/datasets/iotdataset-2023.html); extract
into `data/raw/ciciot2023/` and use the `*-ciciot2023` targets.

**CVEs** — `data/kb/cve_curated.csv` is a template; add only descriptions
copied from cited authoritative sources.

## Running the pipeline end to end

```bash
# 1. Data
make load-cicids2017                 # add DEV_SAMPLE=10000 for a quick smoke run
make eda-cicids2017                  # → reports/eda_cicids2017.md
make preprocess-cicids2017           # → data/processed/*, reports/split_summary.*

# 2. Tier 1
make tier1-benchmark DATASET=cicids2017   # → models/tier1/*, reports/tier1_benchmark.*  (long-running)

# 3. Calibration and gate
make calibrate-cicids2017            # → reports/calibration_report.*
make gate-cicids2017                 # → reports/gate_report.*  (fitted thresholds)

# 4. Knowledge base (already built in the repo; re-run after changes)
make kb-build                        # → models/kb_index/*, reports/retrieval_eval.*

# 5. Score flows
make run-cascade INPUT=flows.csv OUT=out.jsonl GATE_PROFILE=p10
```

Notes:

- Choose zero-day classes from the **measured** EDA counts before
  preprocessing (`preprocess.zeroday_classes`; currently `[Other, Infiltration]`).
- After the benchmark and gate run, set `tier1.model` and the gate thresholds in
  the config from the reports — never by hand-picking values.
- Each step stops with an actionable message if its inputs are missing.

## Scoring flows: CLI and demo

```bash
python -m src.cli run --input flows.csv --gate-profile p10 --out out.jsonl \
       [--dataset cicids2017] [--batch-size 256] [--concurrency 4]
```

The input CSV needs the raw CICIDS2017 feature columns. The run writes one
JSON line per flow and `reports/run_stats.json` (counts, escalations, LLM
calls, cache hits, tokens, per-stage latency, config and git commit).

```bash
make demo        # Streamlit UI: upload a CSV, pick rows, run the cascade, inspect each decision
```

The demo has no built-in sample flows and shows which artifacts are missing
instead of predicting when the pipeline is not ready.

## Output format

Every flow yields exactly one `OutputRecord` (`src/schema.py`):

| Field | Type | Meaning |
| --- | --- | --- |
| `flow_id` | str | flow identifier |
| `final_classification` | str | Tier-1 label, or Tier-2 `Likely Benign` / `Likely Malicious` / `Needs Human Review` |
| `explanation` | str | plain-English rationale |
| `attack_technique` | str \| null | ATT&CK ID (`T####` / `T####.###`) |
| `confidence` | float [0, 1] | calibrated Tier-1 confidence |
| `recommended_action` | str | next step for an analyst |
| `evidence_used` | list[str] | retrieved passage IDs (empty for Tier 1) |
| `tier_reached` | 1 \| 2 | 2 = escalated |
| `llm_invoked` | bool | whether the LLM was actually called |

## Configuration

All settings live in [`configs/config.yaml`](configs/config.yaml) and are
validated by `src/config.py`. Main sections: `data`, `split`, `preprocess`,
`tier1`, `gate`, `shap`, `rag`, `llm`, `pipeline`, `eval`. The served family
and gate thresholds are promoted from fitted reports. Use another file
with `CONFIG=my.yaml` (Make) or `--config my.yaml` (CLIs).
Full reference: [docs/11_configuration_reference.md](docs/11_configuration_reference.md).

## Testing and linting

```bash
make test    # pytest (synthetic fixtures; numbers in tests are not dataset results)
make lint    # ruff check src tests app
make submission-report  # regenerate the final tables and figures from published JSON
```

## Documentation

Detailed, plain-language docs are in [`docs/`](docs/README.md):

| | |
| --- | --- |
| [Project overview](docs/01_project_overview.md) | [Architecture](docs/02_architecture.md) |
| [Setup and installation](docs/03_setup_and_installation.md) | [Data pipeline](docs/04_data_pipeline.md) |
| [Tier 1 models](docs/05_tier1_models.md) | [Calibration and gate](docs/06_calibration_and_gate.md) |
| [Explainability and ATT&CK mapping](docs/07_explainability_and_attack_mapping.md) | [Knowledge base and retrieval](docs/08_knowledge_base_and_retrieval.md) |
| [Tier 2 LLM](docs/09_tier2_llm.md) | [Cascade, CLI and demo](docs/10_cascade_cli_and_demo.md) |
| [Configuration reference](docs/11_configuration_reference.md) | [Testing and quality](docs/12_testing_and_quality.md) |
| [Experiments E1–E7](docs/13_experiments_and_evaluation.md) | [Status and roadmap](docs/14_project_status_and_roadmap.md) |
| [Glossary](docs/15_glossary.md) | [Research objectives](docs/16_research_objectives.md) |
| [Progress log](docs/PROGRESS.md) | |

Reports: [`reports/results.md`](reports/results.md) (experiment status),
[`reports/draft_report.md`](reports/draft_report.md),
[`reports/expectations_audit.md`](reports/expectations_audit.md).

## Roadmap

1. Collect independent reviews of the retrieval queries and ATT&CK mappings, then obtain blinded explanation ratings from two raters.
2. Evaluate the explanation-first policy on a fresh holdout and capture complete telemetry for an exact token-matched comparison.
3. Reproduce the full pipeline independently and evaluate generalization on a second dataset.

Full plan: [docs/14_project_status_and_roadmap.md](docs/14_project_status_and_roadmap.md).

## Contributing rules

Binding rules are in [`AGENTS.md`](AGENTS.md). In short: fixed seeds; no data
leakage; everything configurable and reachable from `make`; every experiment
writes metrics JSON; type hints and docstrings; **never fabricate** numbers or
IDs; stop and record blockers instead of faking; append to
`docs/PROGRESS.md`; `make test` and `make lint` must pass.

## Data sources and acknowledgements

- **CICIDS2017** — Canadian Institute for Cybersecurity, University of New
  Brunswick: Sharafaldin, Lashkari and Ghorbani, *Toward Generating a New
  Intrusion Detection Dataset and Intrusion Traffic Characterization*,
  ICISSP 2018. Cite the dataset when using it.
- **MITRE ATT&CK®** — Enterprise ATT&CK v20.0 STIX data from
  [`mitre-attack/attack-stix-data`](https://github.com/mitre-attack/attack-stix-data).
  ATT&CK is a registered trademark of The MITRE Corporation.
- **Embeddings** — `sentence-transformers/all-MiniLM-L6-v2`.

## License

No license file has been added to this repository yet. Dataset and ATT&CK
terms apply to the respective data.
