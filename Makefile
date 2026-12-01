# Cascade-XID — reproducible entry points.
# Every pipeline script must be reachable from a target in this file and read its
# parameters from configs/config.yaml.

VENV ?= .venv

ifeq ($(OS),Windows_NT)
SHELL := /usr/bin/bash
VENV_PY := $(VENV)/Scripts/python.exe
PYTHON ?= py -3.11
else
VENV_PY := $(VENV)/bin/python
PYTHON ?= python3.11
endif

CONFIG ?= configs/config.yaml

.PHONY: setup venv install dirs test lint clean load-cicids2017 load-ciciot2023 eda-cicids2017 eda-ciciot2023 preprocess-cicids2017 preprocess-ciciot2023 tier1-benchmark calibrate-cicids2017 calibrate-ciciot2023 gate-cicids2017 gate-ciciot2023 kb-build kb-eval run-cascade demo

setup: venv install dirs
	@$(VENV_PY) -c "from src.config import load_config; c = load_config('$(CONFIG)'); print('config OK:', c.project_name, '| seed', c.seed, '| splits', c.split.train, c.split.val, c.split.test)"

venv:
	@test -x $(VENV_PY) || $(PYTHON) -m venv $(VENV)

install: venv
	@$(VENV_PY) -m pip install --upgrade pip
	@$(VENV_PY) -m pip install -r requirements-dev.txt

dirs:
	@$(VENV_PY) -c "from src.config import load_config, ensure_directories; ensure_directories(load_config('$(CONFIG)'))"

test:
	@$(VENV_PY) -m pytest

lint:
	@$(VENV_PY) -m ruff check src tests app

# Phase 1: data loading and EDA
# Optionally pass DEV_SAMPLE=50000 for fast development.
DEV_SAMPLE ?=

load-cicids2017:
	@$(VENV_PY) -m src.data.loader --dataset cicids2017 --config $(CONFIG) \
		$(if $(DEV_SAMPLE),--dev-sample $(DEV_SAMPLE),)

load-ciciot2023:
	@$(VENV_PY) -m src.data.loader --dataset ciciot2023 --config $(CONFIG) \
		$(if $(DEV_SAMPLE),--dev-sample $(DEV_SAMPLE),)

eda-cicids2017:
	@$(VENV_PY) -m src.data.eda --dataset cicids2017 --config $(CONFIG) \
		$(if $(DEV_SAMPLE),--dev-sample $(DEV_SAMPLE),)

eda-ciciot2023:
	@$(VENV_PY) -m src.data.eda --dataset ciciot2023 --config $(CONFIG) \
		$(if $(DEV_SAMPLE),--dev-sample $(DEV_SAMPLE),)

# Phase 2: leakage-safe preprocessing and stratified splits.
preprocess-cicids2017:
	@$(VENV_PY) -m src.data.preprocess --dataset cicids2017 --config $(CONFIG) \
		$(if $(DEV_SAMPLE),--dev-sample $(DEV_SAMPLE),)

preprocess-ciciot2023:
	@$(VENV_PY) -m src.data.preprocess --dataset ciciot2023 --config $(CONFIG) \
		$(if $(DEV_SAMPLE),--dev-sample $(DEV_SAMPLE),)

# Phase 3: train and benchmark Tier-1 candidates on the processed splits.
# DATASET ?= cicids2017; override with `make tier1-benchmark DATASET=ciciot2023`.
DATASET ?= cicids2017

tier1-benchmark:
	@$(VENV_PY) -m src.tier1.train --resume --dataset $(DATASET) --config $(CONFIG)

# Phase 4: probability calibration and the confidence gate.
calibrate-cicids2017:
	@$(VENV_PY) -m src.tier1.calibrate --dataset cicids2017 --config $(CONFIG)

calibrate-ciciot2023:
	@$(VENV_PY) -m src.tier1.calibrate --dataset ciciot2023 --config $(CONFIG)

gate-cicids2017:
	@$(VENV_PY) -m src.gate.gate --dataset cicids2017 --config $(CONFIG)

gate-ciciot2023:
	@$(VENV_PY) -m src.gate.gate --dataset ciciot2023 --config $(CONFIG)

# Build the locally sourced ATT&CK/CVE corpus, FAISS index, and retrieval report.
kb-build:
	@$(VENV_PY) -m src.rag.build_kb --config $(CONFIG)

kb-eval:
	@$(VENV_PY) -m src.rag.retriever --config $(CONFIG)

INPUT ?= flows.csv
OUT ?= out.jsonl
GATE_PROFILE ?= p10

run-cascade:
	@$(VENV_PY) -m src.cli run --config $(CONFIG) --input $(INPUT) --gate-profile $(GATE_PROFILE) --out $(OUT) $(if $(DATASET),--dataset $(DATASET),)

demo:
	@$(VENV_PY) -m streamlit run app/demo.py --server.headless true --server.address 127.0.0.1

clean:
	@rm -rf $(VENV) .pytest_cache .ruff_cache
	@find . -name '__pycache__' -type d -prune -exec rm -rf {} +

.PHONY: select-model select-gate
select-model:
	@$(VENV_PY) -m src.eval.promote model --config $(CONFIG)
select-gate:
	@$(VENV_PY) -m src.eval.promote gate --config $(CONFIG)

.PHONY: port-ablation
port-ablation:
	@$(VENV_PY) -m src.eval.port_ablation --config $(CONFIG)

.PHONY: experiments e1 e2 e3 e4 e5 e6 e7
experiments: e1 e2 e3 e4 e5 e6 e7
e1 e2 e3 e4 e5 e6 e7:
	@$(VENV_PY) -m src.eval.experiments $@ --config $(CONFIG)

.PHONY: kb-compare
kb-compare:
	@$(VENV_PY) -m src.rag.compare_embeddings --config $(CONFIG) --model-path "$(EMBEDDING_PATH)" --chunk-sizes $(CHUNK_SIZES)

.PHONY: tier1-class-results
tier1-class-results:
	@$(VENV_PY) -m src.eval.benchmark_summary --config $(CONFIG)

.PHONY: e7-ratings
e7-ratings:
	@$(VENV_PY) -m src.eval.rater_agreement --config $(CONFIG)

.PHONY: tier2-reliability
tier2-reliability:
	@$(VENV_PY) -m src.eval.reliability --config $(CONFIG) --stats reports/run_stats_real200.json --samples reports/tier2_samples/real200 --records reports/private_runs/real200.jsonl --out reports/tier2_reliability.json

.PHONY: e3-error-capture
e3-error-capture:
	@$(VENV_PY) -m src.eval.routing_control --config $(CONFIG)

.PHONY: experiment-figures
experiment-figures:
	@$(VENV_PY) -m src.eval.experiment_figures --config $(CONFIG)

.PHONY: e4-validator-pilot
e4-validator-pilot:
	@$(VENV_PY) -m src.eval.validator_pilot --config $(CONFIG)

.PHONY: experiment-summary
experiment-summary:
	@$(VENV_PY) -m src.eval.report_results --config $(CONFIG)

.PHONY: ollama-runtime
ollama-runtime:
	@$(VENV_PY) -m src.eval.runtime_provenance --config $(CONFIG)

.PHONY: e3-gate-ablations
e3-gate-ablations:
	@$(VENV_PY) -m src.eval.gate_ablations --config $(CONFIG)

ROUTED_PER_SPLIT ?= 8
.PHONY: compare-prompts
compare-prompts:
	@$(VENV_PY) -m src.eval.prompt_comparison --config $(CONFIG) --routed-per-split $(ROUTED_PER_SPLIT)

.PHONY: review-report
review-report:
	@$(VENV_PY) -m src.eval.review_report --config $(CONFIG)

REVIEW_RECORDING ?= reports/private_runs/test_sample_review_resume.jsonl
REVIEW_PREFIX ?= 1000
.PHONY: e7-review-export
e7-review-export:
	@$(VENV_PY) -m src.eval.rating_review --config $(CONFIG) --recording $(REVIEW_RECORDING) --prefix $(REVIEW_PREFIX)

.PHONY: e7-review-ratings
e7-review-ratings:
	@$(VENV_PY) -m src.eval.rater_agreement --config $(CONFIG) --review-prefix

.PHONY: submission-report
submission-report:
	@$(VENV_PY) -m src.eval.submission --config $(CONFIG)
