# Expectations versus available evidence

This audit covers the research claims in the repository. A human-review fallback counts as an alert for binary triage and as an abstention for exact multiclass scoring.

| Research claim | Current evidence | Remaining uncertainty |
| --- | --- | --- |
| The p10 gate escalates 5% to 15% of flows | It escalated 50,318 of 504,463 test flows (9.97%, bootstrap 95% CI 9.89% to 10.05%). [Gate report](gate_report.json) | Generalization beyond this capture is unmeasured. |
| Escalation improves final detection | The cascade reduced pilot binary macro-F1 from 1.0000 to 0.9350 (paired change 95% CI -0.1137 to -0.0269). [Pilot audit](tier2_reliability.json) | Tier 1 made zero errors in the 200-flow pilot. |
| The gate outperforms random escalation at equal cost | At the same escalation count it captured 433 of 436 errors, versus 46 for random routing. [Routing control](e3_error_capture.json) | Equal-token final quality remains unmeasured. |
| SHAP and retrieval improve Tier 2 | Replaying the pilot without validation gave binary macro-F1 0.9581. [Validator replay](e4_validator_pilot.json) | This pilot isolates validation. Attribution of quality changes to SHAP and retrieval requires their own ablations. |
| The cascade identifies unfamiliar attacks | On the 47-flow zero-day split, 25 escalated and all 25 fell back to human review. [Zero-day results](e5.json) | Neither class received a validated malicious verdict from Tier 2. |
| The system produces correct ATT&CK mappings | Held-out retrieval Recall@3 was 4/30, bootstrap 95% CI 3.3% to 26.7%, on provisional query labels. [Retrieval](retrieval_eval.json) | Mapping accuracy requires independent review. [E6](e6.json) |
| Gating reduces inference cost | The 200-flow pilot used 122,436 input tokens and 4,419 output tokens across 40 real calls. [Pilot counters](run_stats_real200.json) | Savings against the always-on arm require its measured token counts. The owner has no applicable monetary price. |
| Analysts find the explanations useful | Rater scores are not measured. [Experiment protocol](../docs/13_experiments_and_evaluation.md) | Two independent rating sheets are required. |

The objective scorecard tracks each claim against its full success criteria. [Scorecard](../docs/16_research_objectives.md)
