# 2. How the cascade solves the problem

Follow one row through three decisions. The measurements are available at prediction time. The historical truth label is available later to the evaluator.

1. **Which class best fits the measurements?** The served XGBoost model produces one score for each known class. A calibrator adjusts the probabilities using previous labeled examples. The class with the largest calibrated probability becomes the Tier-1 verdict. The size of that probability is the displayed numeric confidence.
2. **Should we spend more time on this case?** The gate considers both the largest probability and the entropy of the entire distribution. A dominant class gives low entropy. A spread across competing classes gives higher entropy. Low maximum probability **or** high entropy can trigger escalation. Validation rows set the thresholds for the p05, p10 and p15 routing profiles. At a tied boundary, the flow ID and seed give a repeatable tie-break. [Gate implementation](../../src/gate/gate.py)
3. **What evidence can an analyst inspect?** For a routed flow, Tree SHAP ranks features by how much they contributed to the predicted class score. The system combines the class, available protocol and port, and feature wording to retrieve relevant passages. A local LLM receives the flow details, attributions and retrieved text. It proposes a verdict, rationale, optional ATT&CK technique and action. The validator checks the structure and evidence. [Cascade implementation](../../src/pipeline/cascade.py)

![Paths taken by direct and escalated flows](../../reports/figures/submission_architecture.png)

## Why a plausible explanation can still be wrong

SHAP describes what moved the classifier's score. A feature can drive a prediction because of a pattern specific to this dataset. A retrieved passage supplies a possible security interpretation. Its relevance and the correctness of that interpretation require separate evidence. An ATT&CK technique is a description of adversary behavior, while a CVE identifies a particular known vulnerability. A traffic label alone cannot establish either.

## The policy matters

A direct flow finishes at Tier 1. For an escalated flow, the original experiment allowed Tier 2 to determine the final verdict. The live dashboard defaults to **Explanation first**, which keeps the Tier-1 class and shows Tier 2's suggestion or request for human review alongside it. The choice matters most when the two disagree. A schema-valid response can still make an incorrect classification. [Decision policy and scoring](../09_tier2_llm.md)

**Practice question.** Why compare the confidence gate with random routing at the same volume? A policy could capture extra errors simply by sending more flows. Equal volume lets us ask whether uncertainty selected better candidates.
