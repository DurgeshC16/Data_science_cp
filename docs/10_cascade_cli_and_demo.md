# 10. The cascade, the CLI and the demo app

This is where every component is wired together and run on new flows.

Code: `src/pipeline/cascade.py`, `src/cli.py`, `app/demo.py`.

## 10.1 Loading the pipeline (`load_cascade_from_artifacts`)

Given a dataset name and a gate profile, the loader collects every fitted
artifact. If **any** required one is missing it stops with a clear message —
it never invents a threshold or skips preprocessing.

| Loaded item | From |
| --- | --- |
| Chosen Tier-1 task/family | `reports/tier1_benchmark.json` → `selection.chosen` |
| Model artifact | the benchmark run for that task/family with the first configured seed (42) |
| Probability calibrator | `models/tier1/…_calibrator.joblib` (if `gate.use_calibrated_probabilities`) |
| Gate thresholds | `reports/gate_report.json` sweep entry nearest the profile (`p05`, `p10`, `p15`, …) |
| Feature preprocessor | `models/<dataset>_preprocessor.joblib` |
| SHAP percentiles | fitted from `data/processed/<dataset>_train.parquet` |
| SHAP explainer | only if the model is binary RF/XGBoost |
| Retriever | `models/kb_index/` |
| ATT&CK technique names (for validation) | local KB |
| Tier-2 explainer | configured LLM backend (Ollama) |

## 10.2 Processing a batch (`CascadePipeline`)

Rows are streamed in batches of `pipeline.batch_size` (256):

1. Give each row a `flow_id` (its own, or `stream-00000000`, …).
2. Transform features with the train-fitted preprocessor.
3. Tier 1 `predict_proba` on the whole batch (vectorised).
4. Calibrate the probabilities.
5. Compute max-probability and entropy; apply the gate.
6. **Not escalated** → Tier-1 record right away.
7. **Escalated** → sent to a thread pool of `pipeline.tier2_concurrency` (4)
   workers: SHAP → retrieval query → retrieve top-k → Tier 2 → record.
   Any exception in this path yields a `Needs Human Review` record instead of
   crashing the run.
8. Records are yielded **in input order**.

## 10.3 The output record

Every flow produces exactly one `OutputRecord` (`src/schema.py`), written as
one JSON line:

| Field | Tier-1-only record | Tier-2 record |
| --- | --- | --- |
| `flow_id` | input id or `stream-…` | same |
| `final_classification` | Tier-1 label (`Normal`, `Attack`, `DoS`, …) | `Likely Benign` / `Likely Malicious` / `Needs Human Review` |
| `explanation` | templated sentence with the label and confidence | LLM explanation (or fallback text) |
| `attack_technique` | static draft candidate for multiclass labels, else `null` | validated LLM technique, else `null` |
| `confidence` | calibrated Tier-1 max probability | **also** the calibrated Tier-1 max probability |
| `recommended_action` | fixed text ("No immediate action…" / "Review the Tier-1 alert…") | LLM action or fallback |
| `evidence_used` | always `[]` | retrieved passage IDs |
| `tier_reached` | `1` | `2` |
| `llm_invoked` | `false` | `true` only if the LLM was called (not a cache hit) |

Schema rules enforced by pydantic: no extra fields; `confidence` in [0, 1];
ATT&CK IDs must match `T####` / `T####.###`; `llm_invoked = true` requires
`tier_reached = 2`; a tier-1 record may not cite evidence.

Illustrative shape only (field values are placeholders, not a real result):

```json
{"flow_id": "stream-00000000", "final_classification": "<label>",
 "explanation": "<text>", "attack_technique": null, "confidence": <0..1>,
 "recommended_action": "<text>", "evidence_used": [], "tier_reached": 1,
 "llm_invoked": false}
```

## 10.4 Run statistics (`reports/run_stats.json`)

Written after every run: total flows, escalated count, LLM calls, cache hits,
failures, fallbacks, prompt/output token totals, and mean latency per stage
(`tier1`, `calibration`, `gate`, `shap`, `retrieval`, `tier2`, `llm`,
`total_per_flow`), plus the config, dataset, model family/task, gate
thresholds, git commit and whether the work tree was dirty.

## 10.5 Command line

```bash
python -m src.cli run --input flows.csv --gate-profile p10 --out out.jsonl \
       [--dataset cicids2017] [--config configs/config.yaml] [--batch-size 256] [--concurrency 4]

# or
make run-cascade INPUT=flows.csv OUT=out.jsonl GATE_PROFILE=p10 DATASET=cicids2017
```

The input CSV must contain the raw model feature columns (same names as the
CICIDS2017 CSVs; names are normalised with the loader's `normalise_columns`).
Exit codes: `0` success, `1` missing artifact / runtime error, `2` bad input
(missing CSV or no dataset configured).

## 10.6 Streamlit demo (`make demo`)

`app/demo.py` provides an analyst-review UI:

- **Sidebar:** dataset, gate profile (`p05`/`p10`/`p15`), max flows,
  Tier-2 concurrency, optional token prices.
- **Main page:** upload a CSV → choose rows → **Run cascade** → live progress
  and escalation counter → results table → per-flow view with the Tier-1
  confidence, gate decision and, for escalations, the analyst report card,
  ATT&CK link, recommended action, retrieved evidence and a SHAP bar chart.
- **Cost panel:** only shown if the user enters prompt/output token prices;
  compares the observed cascade cost with an "LLM on every flow" baseline that
  assumes the mean observed tokens per call. Without measured uncached LLM
  calls it says "not measured".

There are no built-in sample flows (nothing fabricated). If artifacts are
missing, the app shows what is missing instead of predicting.

## 10.7 Status

| Item | Status |
| --- | --- |
| Pipeline, CLI, demo code | implemented; tested with synthetic fixtures and `MockBackend` |
| Real end-to-end run on CICIDS2017 | **not possible yet** — benchmark, calibration and gate reports are missing, Ollama is not running, and no `flows.csv` exists |
| `reports/run_stats.json` from a real run | not generated |
