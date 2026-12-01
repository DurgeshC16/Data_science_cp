# Cascade-XID course project review

## Contributions and headline findings

Cascade-XID combines a validation-selected multiclass XGBoost model, a calibrated confidence gate, predicted-class Tree SHAP, local retrieval and schema-checked Ollama explanations. The gate concentrates Tier-1 errors into a small set of flows. Classification quality, explanation validity, grounded evidence and resource use have separate measures.

On 504,463 test flows, the served seed achieved **99.91% accuracy**, **95.15% macro precision**, **99.40% macro recall** and **0.9693 macro-F1** (95% bootstrap CI 0.9651 to 0.9734). [Benchmark](tier1_benchmark.json) and [class intervals](tier1_class_results.json).

The calibrated p10 gate escalated **9.97%** (95% CI 9.89% to 10.05%). It captured **433/436** Tier-1 errors versus **46/436** with seeded random routing at 50,318 routes each. Paired error-capture gain 95% CI 85.77 to 91.51 percentage points. [Routing comparison](e3_error_capture.json) and [gate profiles](gate_report.json).

The real-model run on **200** flows recorded **13/14** fallbacks, **40** attempts, 122,436 input tokens and 4,419 output tokens. Counting review as an alert, binary macro-F1 was 1.0000 for Tier 1 and 0.9350 with overrides (paired change 95% CI -0.1137 to -0.0269). [Real-generation audit](tier2_reliability.json).

The override policy corrected 0 Tier-1 binary errors and introduced 8 on that run. [Real-generation audit](tier2_reliability.json).

## Benchmark comparison

| Task | Model | Accuracy | Macro P | Macro R | Macro-F1 mean ± SD | Validation-row p95 latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| binary | Random Forest | 99.90% | 99.76% | 99.87% | 0.9981 ± 0.0000 | 3.579 ms |
| binary | XGBoost | 99.91% | 99.77% | 99.93% | 0.9985 ± 0.0000 | 0.371 ms |
| binary | MLP | 99.37% | 98.61% | 99.16% | 0.9888 ± 0.0010 | 0.051 ms |
| multiclass | Random Forest | 99.22% | 85.96% | 99.31% | 0.8749 ± 0.0015 | 6.424 ms |
| multiclass | XGBoost | 99.91% | 95.16% | 99.38% | 0.9693 ± 0.0000 | 0.523 ms |
| multiclass | MLP | 96.50% | 68.50% | 98.18% | 0.7342 ± 0.0202 | 0.170 ms |

[Three-seed model measurements](tier1_benchmark.json).

![Served multiclass confusion matrix](figures/tier1_confusion_multiclass_xgboost.png)

## Supporting experiments

- **Retrieval.** Held-out Recall@3 was 13.33% on 30 unreviewed queries (95% CI 3.33% to 26.67%). [Retrieval](retrieval_eval.json).
- **Unseen attack classes.** 25/47 escalated (95% CI 38.30% to 68.09%). All escalations reached human review. [Zero-day study](e5.json).
- **Ablations.** Per-class recall, the destination-port shortcut check and nine gate/calibration variants are available. [Class metrics](tier1_class_results.json), [port](port_ablation.json) and [gate ablations](e3_gate_ablations.json).
- **Validator.** On the pilot, first-response binary macro-F1 was 0.9581. The validated policy scored 0.9350, with three additional benign alerts and no change in attacks flagged. [Validator replay](e4_validator_pilot.json).
- **Compact prompt on calibration.** Acceptance 1/8 → 7/8 (paired 95% CI for the change +25.0% to +100.0%). Input tokens 66,888 → 18,078. These are non-test results. [Prompt comparison](prompt_comparison.json).
- **Compact prompt on val.** Acceptance 2/8 → 8/8 (paired 95% CI for the change +50.0% to +100.0%). Input tokens 61,906 → 16,127. These are non-test results. [Prompt comparison](prompt_comparison.json).

![Acceptance by prompt and non-test split](figures/tier2_prompt_acceptance.png)

- **Full-sample detection.** not measured in a completed run.
- **Gate-profile cost and latency.** not measured in a completed run.
- **Generated routing comparison.** not measured in a completed run.
- **SHAP and retrieval ablations.** not measured in a completed run.
- **Blinded case export.** 50 cases from a fixed prefix of 1,000 flows. Ratings are not measured. [Review export](e7_review_export.json).

![Equal-count routing control](figures/e3_error_capture.png)

## PPT update guide

| Previous slide value | Replacement | Scope |
| --- | --- | --- |
| Accuracy 86.2% | **99.91%** | Served multiclass Tier 1, full test split |
| Macro-F1 0.834 | **0.9693** | Same fit and split |
| Escalation 11.7% | **9.97%** | Calibrated p10 gate, full test split |
| RF improvement 2.9 pp | **+0.69 pp accuracy** and **+0.0945 macro-F1** | Three-seed mean XGBoost minus Random Forest, multiclass |
| About 88% fewer LLM invocations | **90.03% of flows avoid Tier-2 routing** | Full-test gate versus routing every flow. Real attempts include retries and require their own denominator. |

Use the held-out above for Tier 1 and the routing table for the central gate claim. Put real-model fallback and binary quality on a separate slide with the sample size. The benchmark used validation for selection. The final test set was reserved for reporting.

## Limitations and next measurements

Cascade-XID is a research prototype. CICIDS2017 labels and destination-port shortcuts can limit generalization. The unseen-class holdout has 47 flows. The validation prompt study has small routed samples. Retrieval and ATT&CK mapping require independent review. Human explanation quality and monetary cost are unmeasured. Cross-dataset testing and an independent reproduction of end-to-end training remain future work.

[Objective scorecard](../docs/16_research_objectives.md) · [Detailed experiments](results.md) · [Demonstration guide](../docs/17_review_guide.md)
