# 7. Data science theory you can explain at the board

## Learning from labeled, imbalanced data

A training example is a feature vector **x** and a known class **y**. Supervised learning estimates a function that maps x to a distribution over possible y. Binary classification collapses attacks into one group. Multiclass classification distinguishes the seven known categories. **Class imbalance** means some categories supply far fewer examples. Stratification preserves their relative proportions in each split. Balanced class weights change how heavily errors on different training classes count. [Preprocessing](../04_data_pipeline.md)

**Leakage** occurs when training or model selection benefits from information that should only be available later. Deduplicating before the split limits identical examples on both sides. Train-only imputation and scaling keep held-out measurements out of the transformation. Even with these controls, flows from the same capture environment can share patterns. Removing destination port changed macro-F1 from 0.9693 to 0.9668. That sensitivity motivates evaluation on a different network. [Port ablation](../../reports/port_ablation.json)

## Probability, calibration and entropy

A classifier can rank its classes correctly yet be overconfident. **Calibration** asks whether flows assigned a given confidence are correct at about that frequency. Isotonic regression fits a nondecreasing relationship between raw score and empirical outcome. A reliability diagram groups predictions by confidence and compares mean confidence with observed accuracy. ECE summarizes the weighted bin gaps. Brier score penalizes squared probability error. Log loss penalizes assigning small probability to the true class. Smaller values are better for all three. [Calibration method and curves](../06_calibration_and_gate.md)

For class probabilities p₁ … pₖ, **entropy** is H = −Σ pᵢ ln pᵢ, with a zero term contributing zero. Concentrating the probability on one class pushes H toward zero. Equal probabilities across k classes give H = ln(k). The gate combines H with the maximum class probability. Moving a routing threshold changes both the fraction sent onward and the errors captured. [Gate code](../../src/gate/gate.py)

## Explaining and retrieving

**Tree SHAP** attributes a change from a baseline model output to individual features for the class being explained. The sign gives direction, and the absolute value ranks contributions. Those contributions describe the tree model's score space. They do not establish physical causation or directly decompose the displayed calibrated probability. [Explainer](../../src/explain/shap_explainer.py)

**Dense retrieval** maps text to vectors and searches for nearby references. The system uses those passages as context for generation, called retrieval-augmented generation. For each evaluation query, Recall@k is the share of expected identifiers found in the first k results, averaged across queries. Mean reciprocal rank rewards finding the first relevant result early. Both measures rely on the quality of the reference labels. [Retrieval metrics](../../src/rag/retriever.py)

## Evaluating decisions under uncertainty

| Quantity | How to calculate it | Question it answers |
| --- | --- | --- |
| Precision | TP / (TP + FP) for one class | Of the flows assigned this label, how many belong to it? |
| Recall | TP / (TP + FN) | Of the flows truly in this class, how many did we find? |
| F1 and macro-F1 | F1 = 2PR / (P + R). Average class F1 values with equal weight. | How well does the classifier balance precision and recall, including rare classes? |
| Escalation rate | Escalated flows / all flows | What share requires extra analysis? |
| Error capture | Escalated Tier-1 errors / all Tier-1 errors | How well does the gate locate mistakes? |
| p95 latency | 95th percentile of recorded durations | How long did all but the slowest roughly 5% of measured operations take? Specify whether the operation is a model call, a single-row prediction or a batch. |

**Paired bootstrap.** To compare two policies on the same flows, resample flow indices with replacement and apply the same sampled indices to both policies. Recompute the metric difference for each draw and derive an interval from that distribution. Pairing preserves the fact that both policies faced the same cases. The interval describes uncertainty within the sampled data. It cannot establish performance on a new network. Across-seed standard deviation instead describes variation across model fits. [Experiment implementation](../../src/eval/experiments.py)

**Board exercise.** Compute Botnet precision and recall from the matrix, then explain why neither fraction answers “how many errors did the gate capture?” Use the three different denominators in the [worked results](06_reading_the_results.md).
