# 7. Explainability (SHAP) and ATT&CK mapping

Before the LLM sees an escalated flow, the project prepares two kinds of
evidence: **why** Tier 1 scored it the way it did (SHAP) and **which attack
techniques** might be relevant (a static lookup plus, in the next step,
retrieval).

## 7.1 SHAP in plain words

SHAP (SHapley Additive exPlanations) splits one prediction into per-feature
contributions. For one flow it answers: "starting from the average score, how
much did each feature push this flow towards *Attack* or towards *Normal*?"

- Positive SHAP value → pushed **toward Attack**.
- Negative SHAP value → pushed **toward Normal**.
- Larger absolute value → more important for this flow.

Code: `src/explain/shap_explainer.py` → `Tier1TreeExplainer`.

### What the explainer returns

For each escalated flow, the top `shap.top_k_features` (default **3**)
features by absolute contribution:

```json
{
  "feature": "<model feature name>",
  "value": <feature value as seen by the model>,
  "value_words": "<low | typical | high> <plain-English meaning>",
  "direction": "toward Attack | toward Normal | neutral",
  "shap_value": <signed contribution>,
  "magnitude": <absolute contribution>
}
```

### Turning numbers into words

`value_words` compares the value against **training-split** percentiles
(25th / 50th / 75th, fitted by `fit_training_percentiles` — never on val/test):

| Position | Word |
| --- | --- |
| below the 25th percentile | `low` |
| 25th–75th percentile | `typical` |
| above the 75th percentile | `high` |

The meaning comes from `configs/feature_dictionary.yaml`. That file is
**currently empty** (`features: {}`), so every feature renders as e.g.
`high flow_bytes_s (meaning TODO)`. This is deliberate — meanings must be
reviewed, not invented — but it weakens both the retrieval query and the LLM
prompt, so filling it in is a priority (see the roadmap).

Note: the cascade passes the **preprocessed** (scaled) feature row to SHAP, so
`value` is in standardised units; the raw values are sent to the LLM
separately as "flow details".

### Limits of the current implementation

- Supports **binary** (`Normal`/`Attack`) **Random Forest and XGBoost** only.
- MLP and multiclass models are rejected on purpose (no unambiguous "direction"
  yet). If the selected Tier-1 model is not a binary tree model, the cascade
  has no SHAP explainer and every escalated flow becomes a
  `Needs Human Review` fallback.
- `shap.background_samples`, `max_display_features`, `benchmark_calls` are
  configured; per-flow SHAP latency on the real model is **not measured**.

## 7.2 The retrieval query

`retrieval_query()` builds a short text query from the flow and the SHAP words:

```
<PROTOCOL> flow | network flow, to port <destination_port>, [service], <value_words of top features>
```

- The service name is used only if it is supplied — it is **never inferred
  from the port**.
- The CICIDS2017 MachineLearningCVE CSVs have no protocol column, so queries
  start with "network flow".

## 7.3 Static ATT&CK lookup

File: `configs/attack_lookup.yaml` · Code: `src/explain/attack_lookup.py`

A small table from unified class → candidate MITRE ATT&CK techniques. Each
candidate cites the ATT&CK page it was taken from, and every label is marked
`needs_human_verification: true`.

| Unified class | Candidate (as recorded in `configs/attack_lookup.yaml`) |
| --- | --- |
| DoS, DDoS | `T1498` Network Denial of Service |
| PortScan/Recon | `T1046` Network Service Discovery |
| BruteForce | `T1110` Brute Force |
| Normal, WebAttack, Botnet/Mirai, Spoofing, Infiltration, Other | no candidate yet (empty on purpose) |

How it is used:

- **Tier-1-only records** for a multiclass label with a candidate get that
  technique in `attack_technique`, and the explanation says it is a draft
  candidate that needs human verification.
- A **binary** "Attack" prediction does not identify an attack class, so it
  gets **no** static technique.
- It is also intended as the reference for the E6 ATT&CK mapping experiment —
  but only after a human has verified it.

## 7.4 Status

| Item | Status |
| --- | --- |
| Tree SHAP code + unit tests | done |
| Feature dictionary meanings | **empty** (TODO) |
| Per-flow SHAP overhead on the real model | not measured |
| ATT&CK lookup human verification | **not done** |
| SHAP for multiclass / MLP | not implemented |
