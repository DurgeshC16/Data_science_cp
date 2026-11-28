# 13. Experiments and evaluation (E1–E7)

The project's claims are tested by seven experiments. Their definitions come
from `reports/results.md` and `reports/expectations_audit.md`. The runners are available as `make e1` through `make e7`, or `make experiments`.
Each writes an aggregate JSON report under `reports/`. Per-flow records, raw
model generations and human rating sheets stay in ignored local directories.
The measured status is recorded in [results](../reports/results.md).

## 13.1 Overview

| ID | Question | Main comparison | Key metrics | Depends on |
| --- | --- | --- | --- | --- |
| **E1** | Detection quality | Tier 1 alone vs full cascade, binary and multiclass | precision, recall, F1 (macro), per-class recall | benchmark, calibration, gate, Ollama, label mapping for Tier-2 classes |
| **E2** | Cost and coverage | gate profiles p05 / p10 / p15 | escalation rate, mean / p95 end-to-end latency, LLM tokens per 1,000 flows, estimated cost per 1,000 flows, cost-vs-F1 Pareto figure | E1 setup + stated price assumptions |
| **E3** | Does gating help? (**central claim**) | Tier 1 only vs LLM on every flow (random subsample, extrapolated) vs **random escalation at the same rate** | quality at comparable cost | E1 setup |
| **E4** | Do RAG and SHAP help Tier 2? | Full / no RAG / no SHAP / neither | classification correctness, ATT&CK accuracy, hallucinated-technique rate | E1 setup + cache key fix (see doc 09) |
| **E5** | Zero-day behaviour | held-out `Other` + `Infiltration` (47 rows) | unseen-class escalation rate, Tier-2 verdict quality | multiclass gate run |
| **E6** | ATT&CK mapping accuracy | Tier-2 technique vs reviewed lookup | top-1 agreement, overall and per class | **human-verified** `attack_lookup.yaml` |
| **E7** | Human evaluation | 50 balanced escalated cases | correctness / clarity / usefulness ratings, inter-rater agreement | real escalated cases + human raters |

## 13.2 Ground rules for running them

- **Test split only, once.** All thresholds, calibrators and model choices are
  frozen before E1–E7 touch the test split.
- **Bounded LLM use.** `eval.sample_cap` (2,000) caps flows sent through the
  evaluation, which bounds LLM calls.
- **Uncertainty.** Report bootstrap confidence intervals
  (`eval.bootstrap_resamples` = 1000, `eval.confidence_level` = 0.95).
- **Equal-cost control (E3).** Random escalation must use exactly the gate's
  escalation rate on the same flows; without it, "gating beats random" is not
  established.
- **Explicit conventions.** Decide and document how Tier-2 classes map to
  Tier-1 labels (e.g. `Needs Human Review` counted as flagged) before looking at
  results.
- **Stated assumptions.** Costs need an explicit GPU-hour or per-token price;
  never present them as billing measurements.
- **Every run writes JSON** to `reports/` with config and git commit.

## 13.3 Statistical caution

- The zero-day holdout has only **47** rows (11 `Other`, 36 `Infiltration`),
  so E5 rates will have wide confidence intervals.
- `WebAttack` (429 test rows) and `Botnet/Mirai` (390 test rows) are small;
  per-class numbers for them will be noisy.
- With `sample_cap = 2000`, a 10 % escalation rate gives ~200 Tier-2 cases —
  enough for overall rates, thin for per-class analysis.

## 13.4 Scoring conventions and review

Likely Benign maps to Normal. Likely Malicious retains the original attack
family when the detector proposed one. Needs Human Review flags the flow for
binary triage and counts as an abstention for exact multiclass agreement.

E3 compares the same flows with identical counts of escalations. Its
single-attempt analysis replays the first observed response for each route.
Each policy gets one attempt per escalation. Input/output tokens and time can
differ, so these costs are reported separately.

For E7, two raters independently fill in their assigned CSV under
`reports/private_runs/e7/`. Score each dimension from 1 through 5.
For correctness, 1 means contradicted by the supplied evidence, 3 means
partly supported and 5 means fully supported. For clarity, use 1 for
uninterpretable, 3 for understandable with effort and 5 for clear on first
reading. For usefulness, use 1 for inapplicable advice, 3 for a plausible
but incomplete action and 5 for a specific action justified by the case.
After both sheets are complete, `make e7-ratings` computes linearly weighted
Cohen's kappa and case-bootstrap intervals for the three dimensions.

Monetary cost is unmeasured because the owner has no applicable unit price.
The resource-cost comparison uses original generation tokens and measured time.
