# Experiment results — research evaluation

## Tier 1 and calibration

XGBoost won the multiclass validation comparison. On the full test split, the
served seed achieved macro-F1 0.96933 (95% bootstrap CI 0.96512 to 0.97343).
Removing destination port and refitting on full training data reduced macro-F1
to 0.96682. The paired improvement with port was 0.00250 (95% CI 0.00060 to
0.00443). This result measures dependence on port in these captures.
[Class results](tier1_class_results.json) and [port ablation](port_ablation.json).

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

## E1 detection quality

On the 200-flow real-LLM pilot, Tier 1 classified all 200 correctly.
Under the prespecified convention that human review raises a binary alert,
the cascade classified 192/200 correctly. Binary macro-F1 changed from 1.0000
to 0.9350 (paired difference -0.0650, 95% bootstrap CI -0.1137 to -0.0269).
Exact multiclass accuracy fell to 187/200. This small sample contained zero
Tier-1 errors for Tier 2 to correct. The larger evaluation remains pending.
[Pilot detection metrics](tier2_reliability.json) and [full Tier-1 benchmark](tier1_benchmark.json).

## E2 — Cost and coverage

| Gate profile | Escalation rate | Mean / p95 end-to-end latency | LLM tokens / 1,000 | Estimated cost / 1,000 |
| --- | --- | --- | --- | --- |
| p05 | not measured | not measured | not measured | not measured |
| p10 | not measured | not measured | not measured | not measured |
| p15 | not measured | not measured | not measured | not measured |

GPU-hour price and per-token prices are not configured, so no cost assumption
can be stated. The cost-vs-F1 Pareto figure was **not generated**.

## E3 routing control

On the same 504,463 test flows, each policy escalated exactly 50,318 flows.
The p10 gate captured 433/436 Tier-1 errors (99.31%). Seeded random escalation
captured 46/436 (10.55%). The paired difference was 88.76 percentage points
(95% bootstrap CI 85.77 to 91.51), conditional on this model and random draw.
This comparison measures the opportunity for Tier 2 to correct errors.
Final quality and retry/token cost require the generated answers for both
policies. [E3 error-capture report](e3_error_capture.json).

## E4 — Tier-2 ablations

On the 200-flow pilot, all 14 escalated flows had a recognizable first
classification. Ten first responses proposed a technique, and all ten contained
IDs found in the retrieved evidence. This checks textual grounding only. Human
mapping accuracy remains unmeasured. The validated cascade emitted zero IDs.

Counting review as an alert, first-response binary macro-F1 was 0.9581 and
served macro-F1 was 0.9350 (paired difference -0.0231, 95% bootstrap CI
-0.0527 to 0.0000). Both flagged all 34 attacks. Validation increased benign
alerts from five to eight. Full-sample SHAP and retrieval ablations remain
pending. [Pilot validator replay](e4_validator_pilot.json).

## E5 — Zero-day holdout

| Measure | Result |
| --- | --- |
| Unseen-class escalation rate | 25/47 (53.2%, bootstrap 95% CI 40.4% to 68.1%) |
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
| 50 balanced escalated cases exported | pending completion of the frozen evaluation sample |
| Correctness / clarity / usefulness ratings | not measured |
| Inter-rater agreement | not measured |

## Measured retrieval

The best development variant retained one passage per technique from the top
20 dense candidates. Recall@3 was 7/30 on development and 4/30 on held-out
queries (13.3%, bootstrap 95% CI 3.3 to 26.7%). All labels await human review.
[Retrieval evaluation](retrieval_eval.json)
