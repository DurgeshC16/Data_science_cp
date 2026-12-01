# 8. A three-member implementation and presentation split

This is a proposed division of work and speaking roles. Each person owns a data science question, implementation files, and a result they can defend. Use the names of the actual contributors when describing completed work.

| Member | Data science responsibility | Primary implementation ownership | What to demonstrate |
| --- | --- | --- | --- |
| 1 · Data and prediction | Leakage-safe preprocessing, stratified splitting, class weighting, supervised learning and Optuna model selection | `src/data/`, `src/tier1/train.py`, loader/preprocessing/Tier-1 tests | Trace one feature row into the seven-class model. Use the Botnet/Mirai confusion counts to explain why precision and recall differ. |
| 2 · Calibration, routing and experiments | Isotonic calibration, predictive entropy, threshold fitting, matched random controls, paired bootstrap and ablations | `src/tier1/calibrate.py`, `src/gate/`, `src/eval/`, calibration/gate/experiment tests | Compare the gate with random at equal routing volume. Explain why the final-quality confidence interval answers a different question. |
| 3 · Explanations and analyst workflow | Predicted-class Tree SHAP, semantic embeddings, vector retrieval and Recall@k | `src/explain/`, `src/rag/`, `src/tier2/`, `src/pipeline/`, `src/cli.py`, `app/`, explanation/retrieval/cascade/UI tests | Take a routed flow from its top feature through the retrieved passage to the validated recommendation or fallback. |

## Handoffs that let the three people work in parallel

1. **Member 1 → members 2 and 3.** Publish the feature list in fitted order, class-label order, preprocessor, model artifact and split identifiers. Member 2 needs probabilities aligned with truth labels. Member 3 needs the tree model, a matching feature row and the predicted class for attribution. Keep flow IDs for joins and labels outside model features.
2. **Member 2 → member 3.** Supply the fitted calibrator and the gate profile with both thresholds and its tie cutoff. The integration code consumes calibrated probabilities and stable flow IDs. A paired example with one direct flow and one routed flow exercises both branches.
3. **Member 3 → member 2.** Return the validated nine-field OutputRecord per flow plus separate detailed telemetry keyed by flow ID. Member 2 joins those outputs to held-out labels and computes accepted, retried and fallback counts. This keeps evaluation labels out of prompts.

## How to avoid editing conflicts

- Agree on the feature/label ordering and OutputRecord contract first. Use the existing fixtures while another member finishes a fitted artifact. Run the real integrated path when the artifacts are available.
- Assign one editor for each shared file. Member 2 integrates `configs/config.yaml`, Make targets and the combined results report. Member 3 integrates `src/schema.py` and the cascade. Members propose interface changes together before the owner updates affected consumers and tests. Member 1 maintains the data and model notes.
- Use separate work branches or commits for those ownership areas, then integrate into `master`. Let Member 2 publish aggregate experiment outputs from a single run configuration so parallel runs cannot overwrite the same report. Run `make test` and `make lint` after integration. Keep raw flows and per-flow recordings local.

## Presentation handoffs

**Member 1:** “We can assign a class to each flow. The next decision is how to recognize cases where that class may be wrong.”

**Member 2:** “At the same routing volume, the gate caught 433 errors and random routing caught 46. What does the analyst actually receive when a case is escalated?”

**Member 3:** Show an accepted explanation and a fallback. Close with the original override result and the rationale for the explanation-first live policy. [Demo walkthrough](04_user_and_backend_walkthrough.md) · [Measured results](06_reading_the_results.md)
