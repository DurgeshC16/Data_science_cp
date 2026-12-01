# 6. Read the results as three experiments

## Could Tier 1 recognize known traffic classes?

On 504,463 known-class test flows, the served multiclass XGBoost achieved **99.907% accuracy** and **0.9693 macro-F1** (95% CI 0.9651–0.9734). Across three seeds, multiclass macro-F1 averaged 0.8749 for Random Forest, 0.9693 for XGBoost and 0.7342 for the MLP. Read the test results after explaining how validation selected the serving model. [Benchmark and class results](../../reports/submission.md#baselines-and-class-performance)

**Work through one class.** In the served XGBoost confusion matrix, rows are true classes and columns are predictions. In the Botnet/Mirai row, 381 flows were correctly identified and 9 were labeled Normal. In the Botnet/Mirai column, 167 Normal flows also received that label. Recall was 381 / 390 = **97.69%**. Precision was 381 / 548 = **69.53%**. The detector caught most true botnet flows, yet an analyst reviewing that alert type would see many false alarms. [Seed-42 confusion matrix](../../reports/tier1_benchmark.json)

## Did the gate send the right flows for a second look?

After isotonic calibration, test expected calibration error fell from 0.0007245 to 0.0001699. At p10, the gate routed **50,318 / 504,463 flows (9.97%)**. The calibrated Tier-1 routing experiment recorded 436 errors. Gating captured **433**, while random selection of the same number of flows captured **46**. The paired error-capture gain was **88.76 percentage points** (95% CI 85.77–91.51). The remaining 90.03% bypassed Tier 2. Retries and cache hits make the number of actual LLM calls a separate measurement. [Calibration](../../reports/calibration_report.json) · [Equal-count routing](../../reports/e3_error_capture.json)

## Did the extra analysis improve the final decision?

| Study | Measured outcome | Interpretation |
| --- | --- | --- |
| E1, original override on 2,000 frozen flows | Binary macro-F1 fell from **0.9982 to 0.8947**. The policy introduced 134 binary errors and corrected zero. | Human-review verdicts count as alerts in binary scoring. Sending Normal traffic to review can therefore introduce false positives. [E1](../../reports/e1.json) |
| Reliability on those flows | 181 of 214 escalations fell back. All 575 returned responses were JSON objects. | Valid JSON is only the first check. Content can still fail validation. No final technique IDs were emitted, leaving the grounding rate unmeasured. [Generation audit](../../reports/tier2_reliability_full.json) |
| E2 and E3, resource controls | The p05/p10/p15 single-attempt comparisons used about 153k/339k/488k original tokens per 1,000 flows. At 214 attempts per policy, the gated-minus-random binary macro-F1 interval was −0.0193 to +0.0206. | More routing consumed more tokens. The paired interval includes zero. The experiment did not establish a final-quality advantage under equal attempts. Exact token matching and monetary cost remain unmeasured. [E2](../../reports/e2.json) · [E3](../../reports/e3.json) |
| E4, same 30 routed cases | The full-input arm had 24 fallbacks. Removing SHAP yielded 14, removing retrieval yielded 1, and removing both yielded 1. | An ablation tests what changes when an input is removed. These counts alone cannot determine which explanation a human finds most useful. [E4](../../reports/e4.json) |
| E5, 47 withheld flows | 25 escalated (53.2%, 95% CI 38.3%–68.1%). All 25 requested human review. | The system showed increased uncertainty on these two withheld classes. This small sample gives limited evidence for other attacks or networks. [E5](../../reports/e5.json) |
| Retrieval and human review | Provisional held-out Recall@3 was 13.33% on 30 queries. E6 mapping accuracy awaits verified labels. E7 exported 50 blinded cases and awaits human ratings. | Semantic retrieval quality, grounding compliance and human usefulness each need a different test. [Objective scorecard](../16_research_objectives.md) |

The compact prompt accepted 8/8 cases versus 2/8 for the original prompt in a small validation trial. The live demo uses the compact prompt and explanation-first policy. Its behavior can be demonstrated, while its generalization to another network and human usefulness remain open. [Prompt comparison](../../reports/prompt_comparison.json)

**Closing line.** “Our clearest result is that uncertainty located the classifier's mistakes efficiently. Our second result is a limitation: the original LLM override made binary decisions worse on the frozen sample. That finding informed the explanation-first demo.”
