# Experiment results — research evaluation

## Tier 1 and calibration

XGBoost won the multiclass validation comparison. On the full test split, the
served seed achieved macro-F1 0.96933 (95% bootstrap CI 0.96512 to 0.97343).
Removing destination port and refitting on full training data reduced macro-F1
to 0.96682. The paired improvement with port was 0.00250 (95% CI 0.00060 to
0.00443). This result measures dependence on port in these captures.
[Class results](tier1_class_results.json) and [port ablation](port_ablation.json).

Class recall for the served XGBoost fit, ordered by test support. [Class results](tier1_class_results.json).

| Test class | Support | Recall | Bootstrap 95% CI |
| --- | ---: | ---: | ---: |
| Botnet/Mirai | 390 | 0.9769 | 0.9615 to 0.9897 |
| WebAttack | 429 | 0.9837 | 0.9697 to 0.9953 |
| BruteForce | 1,831 | 0.9989 | 0.9973 to 1.0000 |
| PortScan/Recon | 18,164 | 0.9997 | 0.9994 to 0.9999 |
| DDoS | 25,603 | 0.9998 | 0.9996 to 1.0000 |
| DoS | 38,749 | 0.9997 | 0.9995 to 0.9998 |
| Normal | 419,297 | 0.9990 | 0.9989 to 0.9991 |

Isotonic calibration reduced test ECE from 0.0007245 to 0.0001699, Brier score
from 0.0017164 to 0.0014705, and log loss from 0.0049009 to 0.0037941.
[Calibration report](calibration_report.json).

| Profile | Test escalation | Tier-1 errors captured (of 436) |
| --- | ---: | ---: |
| p05 | 4.98% | 432 |
| p10 | 9.97% | 433 |
| p15 | 15.11% | 433 |

At p10, the 95% bootstrap intervals were 9.89% to 10.05% for escalation and
98.39% to 100% for error capture. [Gate report](gate_report.json).

## Real-model reliability

Fourteen of 200 stratified test flows escalated. All 40 returned responses
parsed as JSON objects. Thirteen flows exhausted their retries and fell back
to human review (92.9%, bootstrap 95% CI 78.6% to 100%). The final failed
attempts had validation errors in both the explanation and technique fields.
One escalation produced an accepted explanation, with zero numeric-value warnings. No technique ID was emitted, so the grounded-ID rate has no denominator.
The run used 122,436 input and 4,419 output tokens and took 596.9 seconds.
[Run statistics](run_stats_real200.json) and [reliability audit](tier2_reliability.json).

## Schema-guided prompt study

The original and compact prompts were compared on the same eight seeded p10
routes from each of the calibration and validation splits. Ollama received a
JSON Schema for the compact variant. Both versions used the same model and
strict post-generation validation. [Ollama structured output documentation](https://docs.ollama.com/capabilities/structured-outputs).

| Non-test split | Accepted, original | Accepted, compact | Paired gain, 95% CI | Original input tokens | Compact input tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibration | 1/8 | 7/8 | +25 to +100 pp | 66,888 | 18,078 |
| Validation | 2/8 | 8/8 | +50 to +100 pp | 61,906 | 16,127 |

On these eight routed validation flows, each override arm introduced three
binary alert errors and corrected none. Preserving the Tier-1 class gave
0.6667 binary macro-F1 versus 0.3651 when Tier 2 replaced it, counting human
review as an alert. The compact prompt improves validation acceptance on
this small sample. The live dashboard defaults to explanation first and keeps
the original override available for comparison. All 12 technique IDs emitted by the compact variant appeared in retrieved evidence, six per split. No accepted compact answer had a numeric-value warning (0/15). Independent mapping accuracy remains unmeasured. The frozen test queue retains
the original version and policy. [Paired prompt comparison](prompt_comparison.json).

## E1 detection quality

On the 200-flow real-LLM pilot, Tier 1 classified all 200 correctly.
Under the prespecified convention that human review raises a binary alert,
the cascade classified 192/200 correctly. Binary macro-F1 changed from 1.0000
to 0.9350 (paired difference -0.0650, 95% bootstrap CI -0.1137 to -0.0269).
Exact multiclass accuracy fell to 187/200. This small sample contained zero
Tier-1 errors for Tier 2 to correct. Full frozen-sample results, when available, appear below.
[Pilot detection metrics](tier2_reliability.json) and [full Tier-1 benchmark](tier1_benchmark.json).

## E2 — Cost and coverage

In the separate 200-flow p10 pilot, mean token use scaled to 1,000 flows was
612,180 input tokens (95% bootstrap CI 336,035 to 941,122) and 22,095 output
tokens (12,181 to 33,684). The denominator includes the 186 flows that stayed
at Tier 1. All attempts for a flow were resampled together. [Pilot audit](tier2_reliability.json).

The project has no applicable GPU-hour or per-token price. The E2 resource-cost comparison uses measured tokens and time. Completed profile results appear below when available.

## E3 routing control

On the same 504,463 test flows, each policy escalated exactly 50,318 flows.
The p10 gate captured 433/436 Tier-1 errors (99.31%). Seeded random escalation
captured 46/436 (10.55%). The paired difference was 88.76 percentage points
(95% bootstrap CI 85.77 to 91.51), conditional on this model and random draw.
This comparison measures the opportunity for Tier 2 to correct errors.
Final quality and retry/token cost require the generated answers for both
policies. [E3 error-capture report](e3_error_capture.json).

The frozen 2,000-flow sample also supports a routing-only ablation. Each
calibrator was fit on calibration rows and each gate on validation rows.
All nine combinations captured both Tier-1 errors in the sample. Two
errors are insufficient to distinguish the variants by error capture.
[Gate ablations](e3_gate_ablations.json).

| Calibration | Gate criterion | Test escalation (95% CI) | Tier-1 errors captured |
| --- | --- | ---: | ---: |
| none | either | 10.55% (9.25% to 11.90%) | 2/2 |
| none | confidence | 10.50% (9.15% to 11.90%) | 2/2 |
| none | entropy | 10.50% (9.15% to 11.90%) | 2/2 |
| isotonic | either | 10.70% (9.35% to 12.05%) | 2/2 |
| isotonic | confidence | 10.70% (9.35% to 12.05%) | 2/2 |
| isotonic | entropy | 10.70% (9.35% to 12.05%) | 2/2 |
| sigmoid | either | 10.15% (8.85% to 11.50%) | 2/2 |
| sigmoid | confidence | 10.00% (8.70% to 11.35%) | 2/2 |
| sigmoid | entropy | 9.90% (8.60% to 11.25%) | 2/2 |

## E4 — Tier-2 ablations

On the 200-flow pilot, all 14 escalated flows had a recognizable first
classification. Ten first responses proposed a technique, and all ten contained
IDs found in the retrieved evidence. This checks textual grounding only. Human
mapping accuracy remains unmeasured. The validated cascade emitted zero IDs.

Counting review as an alert, first-response binary macro-F1 was 0.9581 and
served macro-F1 was 0.9350 (paired difference -0.0231, 95% bootstrap CI
-0.0527 to 0.0000). Both flagged all 34 attacks. Validation increased benign
alerts from five to eight. The separate SHAP and retrieval comparison uses a prespecified routed subset shared across all E4 arms. [Pilot validator replay](e4_validator_pilot.json).

## E5 — Zero-day holdout

| Measure | Result |
| --- | --- |
| Unseen-class escalation rate | 25/47 (53.2%, E5 bootstrap 95% CI 38.3% to 68.1%). [E5 results](e5.json) |
| Tier-2 verdicts on unseen classes | All 25 escalated flows from the 47-flow holdout fell back to Needs Human Review; zero emitted Likely Malicious. [E5 results](e5.json) |

The 47-flow holdout contained 36 Infiltration flows (14 escalated) and 11 Other flows (all escalated). [Gate report](gate_report.json).

## E6 — ATT&CK mapping

| Measure | Result |
| --- | --- |
| Top-1 agreement, overall | not measured |
| Top-1 agreement, per attack class | not measured |

`configs/attack_lookup.yaml` still marks every label
`needs_human_verification: true`; it is not yet valid evaluation ground truth.

## E7 — Human evaluation

| Item | Status |
| --- | --- |
| 50 balanced escalated cases exported | Exported from 108 escalations in the first fixed 1,000 flows. [Prefix export](e7_review_export.json) |
| Correctness / clarity / usefulness ratings | not measured |
| Inter-rater agreement | not measured |

## Measured retrieval

The best development variant retained one passage per technique from the top
20 dense candidates. Recall@3 was 7/30 on development and 4/30 on held-out
queries (13.3%, bootstrap 95% CI 3.3 to 26.7%). All labels await human review.
[Retrieval evaluation](retrieval_eval.json)

<!-- frozen experiment measurements start -->
## Frozen-sample experiment measurements

### E1 on 2,000 test flows

| Arm | Routed | Binary macro-F1 | 95% CI for difference from Tier 1 | Exact multiclass accuracy |
| --- | ---: | ---: | ---: | ---: |
| full | 10.70% | 0.8947 | -0.1197 to -0.0878 | 90.90% |

| Arm | Tier-1 errors corrected | Errors introduced |
| --- | ---: | ---: |
| full | 0 | 134 |

[E1 measurements](e1.json)

### E2 on 2,000 test flows

Every profile used one generation attempt per escalation.

| Gate | Escalated | Input + output tokens per 1,000 flows | Mean / p95 batch response time (s) | Cache hits |
| --- | ---: | ---: | ---: | ---: |
| p05 | 4.80% | 152,530 | 0.92 / 1.32 | 96 |
| p10 | 10.70% | 338,532 | 1.73 / 2.54 | 214 |
| p15 | 15.40% | 488,246 | 208.32 / 295.73 | 229 |

Timing includes cache hits. Token counts include the original calls for replayed answers. Monetary cost is not measured.
p05 serial replay estimate, mean / p95 batch latency 244.92 / 372.52 s. This adds recorded backend call time for cache hits.
p10 serial replay estimate, mean / p95 batch latency 552.34 / 833.83 s. This adds recorded backend call time for cache hits.
p15 serial replay estimate, mean / p95 batch latency 793.69 / 1082.61 s. This adds recorded backend call time for cache hits.

[E2 measurements](e2.json)

### E3 on 2,000 test flows

| Arm | Routed | Binary macro-F1 | 95% CI for difference from Tier 1 | Exact multiclass accuracy |
| --- | ---: | ---: | ---: | ---: |
| full | 10.70% | 0.8947 | -0.1197 to -0.0878 | 90.90% |
| random | 10.70% | 0.8936 | -0.1222 to -0.0880 | 91.00% |
| always_on_random_subsample | 2.40% | 0.9709 | -0.0366 to -0.0189 | 98.15% |

| Arm | Tier-1 errors corrected | Errors introduced |
| --- | ---: | ---: |
| full | 0 | 134 |
| random | 0 | 136 |
| always_on_random_subsample | 0 | 32 |

The paired 95% interval for gated minus random binary macro-F1 at equal escalation count was -0.0193 to +0.0206.
Exact token-matched quality is not measured. missing observed first-call token counts

[E3 measurements](e3.json)

### E4 on 2,000 test flows

| Arm | Routed | Binary macro-F1 | 95% CI for difference from Tier 1 | Exact multiclass accuracy |
| --- | ---: | ---: | ---: | ---: |
| full | 1.50% | 0.9852 | -0.0202 to -0.0068 | 98.80% |
| no_shap | 1.50% | 0.9921 | -0.0116 to -0.0009 | 99.25% |
| no_rag | 1.50% | 0.9946 | -0.0089 to +0.0017 | 99.65% |
| neither | 1.50% | 0.9928 | -0.0119 to -0.0000 | 99.60% |

| Arm | Tier-1 errors corrected | Errors introduced |
| --- | ---: | ---: |
| full | 0 | 15 |
| no_shap | 1 | 8 |
| no_rag | 2 | 6 |
| neither | 2 | 8 |

[E4 measurements](e4.json)

The blinded export contains 50 escalated cases. Human ratings are recorded separately. [E7 measurements](e7.json)
<!-- frozen experiment measurements end -->
