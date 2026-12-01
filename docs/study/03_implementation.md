# 3. How the project was implemented

There are two timelines. Offline preparation learns how to make decisions from historical data. At demo time the application loads the resulting artifacts and scores incoming rows.

| Offline step | What the program does | What the next step receives |
| --- | --- | --- |
| 1. Ingest and clean | Normalize column names, remove the duplicated forward-header-length feature, clean invalid numeric values, remove exact duplicates and map raw labels to common classes. Remove identifiers from model inputs. | A labeled flow table with traceable row IDs. [Data pipeline](../04_data_pipeline.md) |
| 2. Hold out and split | Set aside Other and Infiltration before fitting. Stratify the seven known classes into train, validation, calibration and test. Fit median imputation, feature filtering and standard scaling using training rows. | Four known-class splits, a separate unseen-class split, a fitted preprocessor and an ordered list of 69 features. [Split report](../../reports/split_summary.json) |
| 3. Train and select | Compare RF, XGBoost and MLP on binary and multiclass labels. Optuna tunes on a seeded train sample capped at 50,000 rows, using validation scores. Fit finalists on full train with three seeds. Select among eligible multiclass tree models using validation macro-F1 and validation-row p95 latency. | Saved classifier, ordered labels, benchmark and serving choice. [Training code](../../src/tier1/train.py) |
| 4. Fit calibration and routing | Fit one-vs-rest isotonic mappings on the dedicated calibration split and renormalize the probabilities. Sweep gate thresholds on validation. Freeze the selected profiles before reporting test performance. | Calibrator, probability and entropy thresholds, and boundary tie rule. [Calibration and gate](../06_calibration_and_gate.md) |
| 5. Prepare the evidence library | Split local ATT&CK material and sourced CVE evidence into searchable passages. Encode text with a sentence embedding model and build the FAISS index. Tune retrieval on development queries and score the held-out queries separately. | Searchable vectors, passage text and identifiers. [Retrieval evaluation](../../reports/retrieval_eval.json) |
| 6. Connect and evaluate | Load artifacts in the cascade, compute SHAP for routed flows, retrieve passages, call Ollama, validate answers and write a record per flow. Fixed samples and paired controls support comparisons. | Dashboard records, run statistics and experiment JSON. [Orchestrator](../../src/pipeline/cascade.py) and [experiments](../../src/eval/experiments.py) |

## Trace one implementation detail

The actual training split contains 1,513,389 flows, validation 252,231,
calibration 252,232 and known-class test 504,463. The separate 47-flow
holdout contains the two withheld classes. Historical labels make evaluation
possible because the evaluator can compare predictions to the answer after
scoring. The model never receives that answer as an input feature.
The seven possible known-class outputs are Normal, Botnet/Mirai, BruteForce,
DDoS, DoS, PortScan/Recon and WebAttack. [Split report](../../reports/split_summary.json)

Open the preprocessing code and follow `fit_preprocessor`, then the stored preprocessor's transform operation. The training median supplies missing values on a future row. Refitting a median on an uploaded batch would make the same row depend on which other rows the user happened to upload. The saved feature order also makes sure a packet-count value reaches the same model input during training and inference. [Preprocessing implementation](../../src/data/preprocess.py)

## What happens when generation fails?

The prompt version, evidence, SHAP inputs, model and generation settings contribute to the cache key. A compatible cached answer can satisfy an escalation. On a fresh call the validator checks JSON, permitted values and identifier grounding against the retrieved material. The original protocol allowed two retries after the first attempt. Exhaustion creates an explicit human-review fallback. Telemetry distinguishes an escalation, an actual model call and a retry. [Tier-2 validator](../../src/tier2/validate.py)

**Practice question.** Why four known-class splits? Train learns model parameters, validation chooses models and thresholds, calibration learns how scores relate to observed outcomes, and test estimates performance after those choices are fixed.

**Try it before the review.** Run `make submission-report` from the project
root to regenerate the tables and figures from the saved experiment JSON.
Open the class-performance table and choose a rare class. In Research
Analytics select multiclass and XGBoost to find the same row. This exercise works without rerunning the benchmark or
calling the LLM. [Submission report](../../reports/submission.md)
