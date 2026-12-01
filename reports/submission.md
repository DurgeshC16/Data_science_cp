# Cascade-XID submission results

This research prototype uses a local, confidence-gated intrusion detection cascade. The comparison separates full-test Tier-1 and routing measurements from the frozen real-generation sample.

## Data and protocol

CICIDS2017 supplied 2,830,743 rows before cleaning. Removing 308,381 exact duplicates left 2,522,362 flows, including the 47 withheld rows. The fitted pipeline uses 69 features.

| Canonical class | Train | Validation | Calibration | Test |
| --- | ---: | ---: | ---: | ---: |
| Botnet/Mirai | 1,172 | 196 | 195 | 390 |
| BruteForce | 5,491 | 915 | 915 | 1,831 |
| DDoS | 76,810 | 12,801 | 12,802 | 25,603 |
| DoS | 116,249 | 19,375 | 19,375 | 38,749 |
| Normal | 1,257,890 | 209,648 | 209,649 | 419,297 |
| PortScan/Recon | 54,491 | 9,082 | 9,082 | 18,164 |
| WebAttack | 1,286 | 214 | 214 | 429 |
| **Total** | 1,513,389 | 252,231 | 252,232 | 504,463 |

The known-class split is 60/10/10/20. Fit preprocessing and models on train, tune and select on validation, fit isotonic calibration on calibration rows, and fit gate thresholds on validation. The test split supplies reporting evidence. [Split artifact](split_summary.json).

![Two-tier inference architecture](figures/submission_architecture.png)

## Baselines and class performance

| Task | Model | Test accuracy | Macro precision | Macro recall | Macro-F1 | Validation-row p95 latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| binary | Random Forest | 99.895% | 0.9976 | 0.9987 | 0.9981 ± 0.00002 | 3.579 ms |
| binary | XGBoost | 99.914% | 0.9977 | 0.9993 | 0.9985 ± 0.00001 | 0.371 ms |
| binary | MLP | 99.368% | 0.9861 | 0.9916 | 0.9888 ± 0.00098 | 0.051 ms |
| multiclass | Random Forest | 99.219% | 0.8596 | 0.9931 | 0.8749 ± 0.00153 | 6.424 ms |
| multiclass | XGBoost | 99.907% | 0.9516 | 0.9938 | 0.9693 ± 0.00003 | 0.523 ms |
| multiclass | MLP | 96.500% | 0.6850 | 0.9818 | 0.7342 ± 0.02022 | 0.170 ms |

The table reports three-seed means with the between-seed standard deviation for macro-F1. The served seed (42) achieved 99.907% accuracy and 0.9693 macro-F1 (95% CI 0.9651 to 0.9734). [Benchmark](tier1_benchmark.json) and [class intervals](tier1_class_results.json).

| Served-seed class | Support | Precision | Recall | F1 | Recall bootstrap 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Botnet/Mirai | 390 | 69.53% | 97.69% | 0.8124 | 96.15% to 98.97% |
| BruteForce | 1,831 | 99.84% | 99.89% | 0.9986 | 99.73% to 100.00% |
| DDoS | 25,603 | 99.98% | 99.98% | 0.9998 | 99.96% to 100.00% |
| DoS | 38,749 | 99.81% | 99.97% | 0.9989 | 99.95% to 99.98% |
| Normal | 419,297 | 99.99% | 99.90% | 0.9995 | 99.89% to 99.91% |
| PortScan/Recon | 18,164 | 98.96% | 99.97% | 0.9947 | 99.94% to 99.99% |
| WebAttack | 429 | 97.91% | 98.37% | 0.9814 | 96.97% to 99.53% |

![Multiclass baseline confusion matrices](figures/submission_confusion.png)

## Calibration, routing, and final decisions

| Test probability score | Raw | Isotonic |
| --- | ---: | ---: |
| ECE | 0.0007245 | 0.0001699 |
| Brier score | 0.0017164 | 0.0014705 |
| Log loss | 0.0049009 | 0.0037941 |

The p10 gate escalated 9.97% of the full test split. At 50,318 routes each, it captured 433/436 Tier-1 errors versus 46/436 for seeded random routing. The paired capture gain 95% CI was 85.77 to 91.51 percentage points. [Calibration](calibration_report.json), [gate](gate_report.json), and [equal-count routing](e3_error_capture.json).

On 2,000 frozen flows, binary accuracy fell from 99.90% to 93.20% and binary macro-F1 fell from 0.9982 to 0.8947 with overrides. The paired macro-F1 change interval was -0.1197 to -0.0878. The policy introduced 134 binary errors and corrected 0. [Generation audit](tier2_reliability_full.json).

E3 assigned 214 attempts to each routing policy. Gated minus random final binary macro-F1 had a paired 95% CI of -0.0193 to +0.0206. Exact token-matched quality was not measured because an observed first-call token count was missing. [E3](e3.json).

![Routing error capture and final detection](figures/submission_routing_quality.png)

## Resource trade-offs

| Gate | Escalation | Original tokens / 1,000 flows | Recorded batch p95 | Serial replay p95 estimate | Binary macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| p05 | 4.80% | 152,530 | 1.32 s | 372.52 s | 0.9643 |
| p10 | 10.70% | 338,532 | 2.54 s | 833.83 s | 0.8947 |
| p15 | 15.40% | 488,246 | 295.73 s | 1082.61 s | 0.8512 |

Recorded batch latency includes cache hits. Serial replay adds the original observed durations of cached calls. The always-on arm used 48 sampled flows. Its estimate per 1,000 flows was 3,056,521 input tokens and 125,146 output tokens. Monetary cost is not measured. [Profiles](e2.json) and [always-on subsample](e3.json).

![Quality vs original generation tokens](figures/e2_quality_vs_tokens.png)

## Ablations, explanation reliability, and unseen classes

E4 varied the SHAP and retrieval inputs on the same 30 routed cases. Each result scores the full 2,000-flow sample, where other flows retain Tier 1. [E4](e4.json).

| E4 arm | Binary macro-F1 | Fallbacks |
| --- | ---: | ---: |
| full | 0.9852 | 24 |
| no_shap | 0.9921 | 14 |
| no_rag | 0.9946 | 1 |
| neither | 0.9928 | 1 |

The original frozen generation run fell back on 181/214 escalations. The compact prompt accepted 8/8 on the small validation trial versus 2/8 for the original. The live UI preserves Tier-1 classification by default. [Reliability](tier2_reliability_full.json) and [prompt trial](prompt_comparison.json).

The original run returned JSON objects on 575/575 returned responses and retried 181/214 routes. The 576 attempted calls recorded 1,763,768 input tokens and 63,560 output tokens. Call p95 was 27.78 s. Grounding rate is unmeasured because the final outputs emitted no technique IDs. [Reliability](tier2_reliability_full.json).

Held-out Recall@3 was 13.33% across 30 provisionally labeled queries. Removing destination port changed the served-seed macro-F1 from 0.9693 to 0.9668. [Retrieval](retrieval_eval.json) and [port ablation](port_ablation.json).

The 47-flow unseen-class holdout escalated 25 (53.2%, 95% CI 38.3% to 68.1%). All routed cases required human review. [E5](e5.json).

## Limitations

The within-capture split and destination-port shortcut may overstate generalization. The unseen-class holdout and prompt study are small. The retrieval query set and ATT&CK labels need independent human review. Human usefulness ratings, monetary cost, exact token-matched final quality and second-dataset performance are not measured. The measured final override policy degraded binary detection on the frozen sample.

[Objective scorecard](../docs/16_research_objectives.md) · [PPT update guide](../docs/18_ppt_update_guide.md) · [Examiner walkthrough](../docs/17_review_guide.md)
