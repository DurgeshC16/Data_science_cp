# External examiner viva

Use the [examiner walkthrough](17_review_guide.md) to run the demo. Keep the
[submission results](../reports/submission.md) available for denominators and
confidence intervals.

| Likely question | Answer |
| --- | --- |
| What is the main contribution? | A calibrated gate routes a small fraction of flows to a local explanation pipeline. We measured both how well routing concentrates errors and how the generated verdicts affect final detection. |
| Where does each model decision get fitted? | Train fits preprocessing and classifiers. Validation picks the model and gate thresholds. Calibration fits the isotonic probability transform. Test reports results. The two unseen classes were held out separately before splitting. |
| Why choose XGBoost and macro-F1? | XGBoost had the highest mean validation macro-F1 among latency-eligible multiclass candidates. Macro-F1 weights classes equally, which matters because Normal accounts for about 83% of known test flows. |
| Does the gate beat random? | For error capture, yes. Both policies routed 50,318 full-test flows. Gating captured 433 of 436 Tier-1 errors and random captured 46. On 2,000 flows, the equal-attempt final-quality interval includes zero. |
| Why did the final cascade score lower? | The original override often classified normal flows for human review. The binary scoring rule treats review as an alert. On the 2,000-flow run it introduced 134 errors and corrected none. |
| What is different about the live UI? | It defaults to explanation first. Tier 1 retains the class and Tier 2 can provide evidence, a defensive action, or a review request. The compact schema-guided prompt was evaluated separately on small non-test samples. |
| What exactly does SHAP explain? | It attributes the predicted Tier-1 class score to the input features. The contributions describe model behavior, and feature wording uses training percentiles. |
| How do you control hallucinations? | The validator checks schema, technique membership in the local KB and support in retrieved evidence. Up to two retries are allowed in the original protocol. Rejections request human review. Reviewed mapping accuracy is still unmeasured. |
| How fast or cheap is the LLM? | Quote recorded batch latency, original token use and the serial replay estimate separately. E3 uses 214 attempts per routing policy. Exact token matching and monetary cost are unmeasured. |
| What happened on unseen classes? | The holdout contained 47 flows. Twenty-five escalated, and all twenty-five required human review. This measures routing and fallback on a small set. |
| Can it generalize to a real SOC? | The benchmark uses a within-capture split on one dataset. Destination port is a known shortcut risk, retrieval labels lack independent review, and no cross-dataset or production validation was done. |
| Can the demo run without Ollama? | Yes. Import the local replay package in Recorded demonstration to retain five saved cases with available SHAP and evidence. Live mode requires the fitted artifacts and uses local Ollama for routed cases. |

Sources for the numbers and implementation are in the [submission report](../reports/submission.md),
[experiment results](../reports/results.md), and [objective scorecard](16_research_objectives.md#166-traceability-objective--experiment--code--status).
