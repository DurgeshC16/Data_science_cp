# 3. Setup and installation

## 3.1 Requirements

| Need | Version / note |
| --- | --- |
| Python | **3.11** (all packages are pinned for 3.11; this machine uses 3.11.9) |
| GNU Make | Any recent version. On Windows this project uses MinGW's `make` (GNU Make 3.82.90 at `C:\MinGW\bin`) together with Git Bash |
| Git | For cloning and for the commit hash recorded in reports |
| Disk | CICIDS2017 raw CSVs + interim + processed parquet take roughly 2.7 GB on this machine (`data/raw` ≈ 2.0 GB including both CSV variants, `data/interim` ≈ 321 MB, `data/processed` ≈ 403 MB) |
| RAM | Full-data training loads ~1.5 M training rows × 69 features. The recorded dashboard uses published reports and needs far less memory. [Tier-1 models](05_tier1_models.md). |
| Ollama (optional) | Needed only for real Tier-2 runs. Default model tag `llama3.1:8b` |

## 3.2 One-command setup

```bash
make setup     # creates .venv, installs requirements-dev.txt, creates data/model/report dirs, validates config
make test      # runs the pytest suite
make lint      # runs ruff on src/, tests/, and app/
```

What `make setup` does, step by step:

1. `venv` — creates `.venv` with `py -3.11` (Windows) or `python3.11` (others)
   if it does not already exist.
2. `install` — upgrades pip and installs `requirements-dev.txt`, which includes
   `requirements.txt` plus `ruff==0.6.8`.
3. `dirs` — creates every directory listed under `paths:` in the config.
4. Loads the config once and prints `config OK: cascade-xid | seed 42 | splits …`.

### Windows notes

- The Makefile sets `SHELL := /usr/bin/bash` on Windows, so run `make` from
  **Git Bash** (or have Git's `bash` on the path).
- If `make` is missing, a MinGW/MSYS2 or Chocolatey GNU Make works. Override the
  Python launcher if needed: `make setup PYTHON="py -3.11"`.

### Manual setup (no Make)

```bash
py -3.11 -m venv .venv                    # Windows
.venv/Scripts/python -m pip install -r requirements-dev.txt
# Linux/macOS: python3.11 -m venv .venv && .venv/bin/python -m pip install -r requirements-dev.txt
```

Then call any step directly, e.g. `.venv/Scripts/python -m src.data.loader --dataset cicids2017`.

## 3.3 Why the versions are pinned

- `numpy==1.26.4` is pinned explicitly because `faiss-cpu==1.8.0.post1` and
  `shap==0.46.0` are built against the NumPy 1.x ABI; NumPy 2.x can break
  their imports (decision in `docs/PROGRESS.md`, Phase 0).
- `torch==2.4.1` installs the default CPU build. Install a CUDA build manually
  if you want GPU training for the MLP.
- `transformers`, `tokenizers` and `huggingface-hub` are pinned to keep
  `sentence-transformers==3.1.1` reproducible.

## 3.4 Getting the data

### CICIDS2017 (required)

1. Register on the official UNB page:
   <https://www.unb.ca/cic/datasets/ids-2017.html>
2. Download **MachineLearningCSV.zip** (the "MachineLearningCVE" archive of
   eight daily CSVs). Check it against the companion `MachineLearningCSV.md5`.
3. Extract the eight CSVs into `data/raw/cicids2017/`.

On this machine the CSVs live in `data/raw/MachineLearningCVE/` and
`data/raw/cicids2017` is a link pointing to that folder
(`docs/PROGRESS.md`, 2026-10-20 entry). A second variant,
`data/raw/TrafficLabelling/`, is also present but is **not used** by the
loader.

Expected files:

```
Monday-WorkingHours.pcap_ISCX.csv
Tuesday-WorkingHours.pcap_ISCX.csv
Wednesday-workingHours.pcap_ISCX.csv
Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
Friday-WorkingHours-Morning.pcap_ISCX.csv
Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

### CICIoT2023 (optional)

Official page: <https://www.unb.ca/cic/datasets/iotdataset-2023.html>. Extract
CSVs into `data/raw/ciciot2023/`. Not downloaded on this machine.

### MITRE ATT&CK knowledge base

Already present in the repository: `data/kb/enterprise-attack.json` (ATT&CK
v20.0, SHA-256 recorded in `data/kb/attack_source.json`) and the built index in
`models/kb_index/`. To re-download:

```bash
curl -L "https://github.com/mitre-attack/attack-stix-data/releases/download/v20.0/enterprise-attack.json" \
     -o data/kb/enterprise-attack.json
make kb-build
```

## 3.5 Setting up the local LLM (for Tier 2)

1. Install Ollama from <https://ollama.com>.
2. Pull the configured model: `ollama pull llama3.1:8b` (or change
   `llm.model` in `configs/config.yaml` to another local tag).
3. Make sure the server answers: `curl http://localhost:11434/api/tags`.

Without Ollama, every escalated flow becomes an explicit
`Needs Human Review` fallback; nothing is faked. On the last check (this
documentation pass) `localhost:11434` was **not reachable**.

## 3.6 Make targets

| Target | What it runs | Needs first |
| --- | --- | --- |
| `setup` | venv + install + dirs + config check | Python 3.11 |
| `test` / `lint` | pytest / ruff | `setup` |
| `load-cicids2017` (`DEV_SAMPLE=N` optional) | `src.data.loader` | raw CSVs |
| `eda-cicids2017` | `src.data.eda` | `load-*` |
| `preprocess-cicids2017` | `src.data.preprocess` | `load-*`, zero-day classes chosen |
| `tier1-benchmark DATASET=cicids2017` | `src.tier1.train` | `preprocess-*` |
| `calibrate-cicids2017` | `src.tier1.calibrate` | `tier1-benchmark` |
| `gate-cicids2017` | `src.gate.gate` | `calibrate-*` |
| `kb-build` / `kb-eval` | `src.rag.build_kb` / `src.rag.retriever` | ATT&CK bundle |
| `run-cascade INPUT=… OUT=… GATE_PROFILE=p10` | `src.cli run` | all of the above (+ Ollama for Tier 2) |
| `demo` | Streamlit `app/demo.py` | all of the above |
| `clean` | removes `.venv` and caches | — |

Every `*-cicids2017` target has a `*-ciciot2023` twin. `CONFIG=path/to.yaml`
overrides the config file for any target.
