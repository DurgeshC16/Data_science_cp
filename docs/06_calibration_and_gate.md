# 6. Probability calibration and the confidence gate

The gate decides which flows are "hard" enough to send to the LLM. It can only
do that well if the model's probabilities are honest, so calibration comes
first.

## 6.1 Why calibrate?

A Random Forest's `predict_proba` is an average of tree votes, XGBoost's is a
boosted score pushed through a sigmoid/softmax, and the MLP's is a softmax.
None of these is guaranteed to be a real probability: a model can say "99 %"
and be right only 90 % of the time. Since the gate compares probabilities to
thresholds, we first fix them.

Command: `make calibrate-cicids2017` · Code: `src/tier1/calibrate.py`

### Methods (`tier1.calibration`)

| Method | How it works | Good for |
| --- | --- | --- |
| `none` | identity | baseline |
| `isotonic` (default) | learns a monotone step function from score to probability, per class | lots of calibration data (we have 252,232 rows) |
| `sigmoid` (Platt) | fits a logistic curve to the class score | small data, smooth correction |

For multiclass models each class is calibrated **one-vs-rest** and rows are
re-normalised to sum to 1. This is an approximation and the report says so.
If a class has only one label value in the fit split, it is left uncalibrated
and listed under `identity_classes` rather than fitting something arbitrary.

### Which split is used?

The calibrator is fitted on `gate.calibrator_fit_split` — by default the
dedicated **`calibration`** split (10 %). `val` is the alternative and matches
the wording in `AGENTS.md`. Either way it is never train and never test.

### How calibration quality is measured

| Metric | Meaning (lower is better) |
| --- | --- |
| **ECE** (expected calibration error) | bin predictions by confidence (`eval.calibration_bins` = 15) and average the gap between confidence and accuracy |
| **Brier score** (multiclass) | mean squared error between the probability vector and the one-hot truth |
| **Log loss** | penalises confident wrong answers heavily |

Reported before and after calibration on the fit split, on validation and (for
reporting only, after every calibrator is frozen) on test. A reliability
diagram is drawn per (task, family).

### Artifacts

- `models/tier1/<dataset>_<task>_<family>_seed<seed>_calibrator.joblib`
  (stored as a plain dict so it loads from any process — this fixed a pickling
  bug found in Phase 4)
- `reports/calibration_report.{json,md}`
- `reports/figures/tier1_reliability_<task>_<family>.png`

## 6.2 The confidence gate

Command: `make gate-cicids2017` · Code: `src/gate/gate.py`

### Two uncertainty scores

For each flow, from its (calibrated) probability vector `p`:

- **Top-1 probability** `max(p)` — how sure the model is about its best guess.
- **Predictive entropy** `−Σ pᵢ log pᵢ` — how spread out the probabilities are
  (unit set by `gate.entropy_base`: `natural` = nats, or `bits`).

### The escalation rule

```
escalate  if  max(p) < max_prob_threshold   OR   entropy(p) > entropy_threshold
```

### How thresholds are fitted (never guessed)

On the **validation** split (`gate.threshold_fit_split: val`):

1. For each of `gate.grid_steps` (101) quantile levels `t` from 0 to 1:
   - `max_prob_threshold = t-quantile of max(p)` (would escalate the least
     confident `t` share),
   - `entropy_threshold = (1−t)-quantile of entropy` (would escalate the most
     uncertain `t` share),
   - compute the escalation rate of their OR.
2. Keep candidates whose rate is inside
   `[target_escalation_rate_min, target_escalation_rate_max]` = **[0.05, 0.15]**.
3. Choose the one closest to the band midpoint (0.10); ties → lower rate.
4. If **no** candidate lands in the band, the run fails with the closest
   achievable rate. A threshold that misses its target is never reported as
   if it succeeded.

The full sweep is saved, so the cascade can later pick a different operating
point by name: `--gate-profile p05`, `p10` or `p15` picks the sweep entry whose
validation escalation rate is closest to 5 %, 10 % or 15 %
(`src/pipeline/cascade.py::select_gate_thresholds`).

### What the gate report contains

For each benchmarked (task, family, seed) run, and for the fit split, test and
the zero-day holdout:

| Field | Meaning |
| --- | --- |
| `escalation_rate` | share of flows sent to Tier 2 |
| `accuracy_all` | Tier-1 accuracy on everything |
| `accuracy_tier1_only` | accuracy on flows the gate kept (should be high) |
| `accuracy_escalated` | accuracy on escalated flows (should be low — those are the hard ones) |
| `error_capture_rate` | share of Tier-1 mistakes that were escalated — the key "is the gate useful?" number |
| `per_class` | escalation rate per true class |
| `placeholder_thresholds` | the config's placeholder values, clearly labelled as **not fitted** |

The zero-day measurement is only meaningful for the **multiclass** task: in
the binary task, held-out classes are just ordinary "Attack" rows.

Artifacts: `reports/gate_report.{json,md}`,
`reports/figures/gate_sweep_<task>_<family>.png`,
`reports/figures/gate_entropy_<task>_<family>.png`.

## 6.3 Config values to know

| Key | Current value | Status |
| --- | --- | --- |
| `gate.max_prob_threshold` | 0.75 | **PLACEHOLDER** — replace with the fitted value from `gate_report.json` |
| `gate.entropy_threshold` | 1.0 | **PLACEHOLDER** |
| `gate.target_escalation_rate_min / max` | 0.05 / 0.15 | target band |
| `gate.use_calibrated_probabilities` | true | gate scores calibrated probabilities |
| `gate.calibrator_fit_split` | calibration | |
| `gate.threshold_fit_split` | val | |

## 6.4 Status and a risk to watch

- Calibration and gate have **not run** on CICIDS2017 because the Tier-1
  benchmark report does not exist. ECE, thresholds, escalation and
  error-capture rates are **not measured**.
- **Risk (not yet observed, worth checking on the first real run):** tree
  models on CICIDS2017 are often extremely confident, and isotonic calibration
  outputs a small number of distinct probability values. Many tied scores make
  the escalation rate jump in large steps between quantile levels, so the
  5–15 % band could be unreachable and the gate step would stop with an error.
  If that happens, the options are: sigmoid calibration, a finer tie-breaking
  score, or widening the band — each must be recorded as a decision in
  `docs/PROGRESS.md`.
