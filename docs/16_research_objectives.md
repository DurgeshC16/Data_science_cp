# 16. Research objectives

This page fixes the **primary objectives** of Cascade-XID. They come from the
limitations and research gaps of the 15 base papers in
`data/Cascade_XID_Literature_Review.xlsx` (sheet *Literature Review*). Every
later phase must say which objectives it advances, and the project is not
"done" until each primary objective's success criteria have been measured and
reported, whatever the outcome.

> **Source note.** Paper summaries below are taken from the literature-review
> workbook. Its *Notes* sheet says that only Sr 4, 5, 13 and 14 were checked
> against the papers themselves. The rest follow the project report's
> summaries and should be checked against each paper's abstract and conclusion
> before they are cited. Paper numbers below are the workbook's `Sr No`.
> Report reference numbers are in brackets, for example Sr 6 = report [18].

---

## 16.1 The papers in one table

| Sr | Paper (year) | Report ref | Group | What it offers us | Main gap relative to Cascade-XID |
| --- | --- | --- | --- | --- | --- |
| 1 | Sharafaldin et al., CICIDS2017 (2018) | [4] | Data | The benchmark dataset | Needs de-duplication and leak-free splits; no explanations or ATT&CK labels; no handling of uncertain flows |
| 2 | Neto et al., CICIoT2023 (2023) | [10] | Data | Large IoT dataset | Fine-grained / rare classes are hard; no zero-day or cost evaluation; no explanations |
| 3 | Mirsky et al., Kitsune (2018) | [3] | Fast detection | Lightweight online detector | Anomaly score only: no attack type, no reason, no escalation path |
| 4 | Ali et al., DL vs ML on CICIDS2017 (2025) | [14] | Fast detection | Tree models are the best performers on flow data | No latency measurement, no uncertainty analysis, no explanations; XGBoost not evaluated |
| 5 | Yagiz & Goktas, LENS-XAI (2025) | [13] | Explainable IDS | Lightweight model + attribution XAI | One model handles all traffic; feature scores, not narratives; no ATT&CK; no routing |
| 6 | Ali & Kostakos, HuntGPT (2023) | [18] | ML + XAI + LLM | RF + SHAP/LIME + LLM dashboard | LLM on every alert; proprietary cloud API; no RAG; no ATT&CK; no reliability test |
| 7 | Houssel et al., Explainable NIDS with LLMs (2024) | [21] | LLM explainers | LLMs explain well but detect poorly | Doesn't say *when* to call the LLM; no grounding; no cost analysis |
| 8 | Houssel et al., eX-NIDS (2025) | [26] | LLM explainers | Structured prompt context improves explanations | LLM on every flagged flow; no external retrieval; no ATT&CK IDs |
| 9 | Palma et al., LLM log analysis (2025) | [24] | LLM explainers | Local open LLMs are competitive | LLM on every log; not flow-based NIDS data; no ATT&CK |
| 10 | Habibzadeh et al., LLMs for SOCs survey (2025) | [25] | Survey | Cost, latency, trust and privacy are open barriers | No concrete cost-aware architecture |
| 11 | Chen et al., FrugalGPT (2023) | [45] | Cost-aware LLM | LLM cascades cut cost | General NLP tasks only; learned scorer rather than calibrated detector confidence; never applied to IDS |
| 12 | Belcastro et al., KLAGE (2025) | [39] | Grounded explanation | Detect → explain → report with a knowledge graph | Every event goes through the full pipeline; KG rather than ATT&CK RAG; no cost/coverage analysis |
| 13 | Gaspar et al., LIME & SHAP on MLP (2024) | [33] | XAI | SHAP/LIME work for IDS | Attribution only; costly at line rate; no strategy to explain only what needs explaining |
| 14 | Grigorescu et al., CVE2ATT&CK (2022) | [32] | ATT&CK mapping | Automated CVE → technique mapping | Hard task with modest accuracy; not connected to live detection; no reasons given |
| 15 | Meng et al., Vulnerabilities of LLM-assisted CTI (2025) | [42] | LLM reliability | Catalogue of LLM failure modes | No evaluated mitigation inside an IDS pipeline |

### Top 8 base papers (most important for Cascade-XID)

Ranked by how directly each paper shapes our design and our claimed
contribution. The same list is in the workbook's *Notes* sheet (section E),
and the workbook's new column I maps every paper to objectives.

| Rank | Sr | Paper | Why it is a base paper | Objectives it drives |
| ---: | ---: | --- | --- | --- |
| 1 | 6 | HuntGPT [18] | Closest existing system (RF + SHAP + LLM). Its gaps (LLM on every alert, cloud API, no RAG/ATT&CK) are exactly what we add | O2, O3, O4, O5, O7 |
| 2 | 11 | FrugalGPT [45] | Source of the LLM-cascade / selective-escalation idea; we replace its learned scorer with calibrated detector confidence | O2, O3 |
| 3 | 1 | CICIDS2017 [4] | The dataset every experiment uses; its duplicates and imbalance shape our data protocol | O1, O6 |
| 4 | 7 | Explainable NIDS using LLMs [21] | Evidence that LLMs explain well but detect poorly, which justifies "ML detects, LLM explains" | O2, O4 |
| 5 | 8 | eX-NIDS [26] | Structured prompt context for LLM explanations, the pattern behind our Tier-2 prompt | O3, O4, O5 |
| 6 | 5 | LENS-XAI [13] | Closest lightweight explainable-IDS precursor; one model for all traffic, no routing | O1, O2, O4 |
| 7 | 12 | KLAGE [39] | Closest detect → explain → report pipeline with knowledge grounding, but no cost-aware routing | O3, O4, O8 |
| 8 | 15 | Vulnerabilities of LLM-assisted CTI [42] | Catalogues LLM failure modes, which motivates our validation, grounding and fallback | O4, O5 |

Next in line: Sr 4 (DL vs ML on CICIDS2017, [14]) supports the tree-based
Tier 1, and Sr 14 (CVE2ATT&CK, [32]) shows why ATT&CK mapping needs grounding.

> Seven of these eight (all except Sr 5) are marked in the workbook's *Notes* as
> **not yet checked against the full paper**. Because they are the base
> papers, read at least the abstract, method and conclusion of each before
> presenting them.

## 16.2 The gaps, grouped

Several papers share the same gaps:

| Gap | Papers | In one sentence |
| --- | --- | --- |
| **G1. No selective LLM use** | 6, 7, 8, 9, 12, 5 | Systems call the expensive reasoning stage on every event (or have no second stage at all) |
| **G2. Cost and latency are not measured** | 4, 6, 7, 9, 10, 12, 2 | Deployment cost is named as a barrier but rarely quantified alongside detection quality |
| **G3. Uncertainty isn't used for routing** | 1, 4, 5, 7, 11 | No paper uses a *calibrated detector's* confidence to decide escalation in an IDS (Sr 11 uses a learned scorer in NLP) |
| **G4. Explanations stop at feature scores** | 5, 13, 3 | Analysts get attribution numbers, not plain-language reasons and actions |
| **G5. No ATT&CK-grounded output** | 1, 2, 5, 6, 7, 8, 9, 12, 14 | Outputs lack standard technique IDs, or ATT&CK mapping is done separately with modest accuracy |
| **G6. No retrieval grounding** | 6, 7, 8, 12, 15 | LLM explanations rely on model memory or only partial context |
| **G7. LLM reliability not tested or mitigated** | 6, 8, 15, 14 | Hallucination and failure modes are known but not guarded against or measured in IDS pipelines |
| **G8. Unseen-attack behaviour not studied** | 2, 3, 15 | Zero-day / novel classes and generalisation are left open |
| **G9. Cloud dependency and privacy** | 6, 10, 9 | Proprietary APIs raise cost and data-privacy concerns; local open models are viable but under-used in NIDS |
| **G10. Weak evaluation hygiene** | 1, 4, 2, 7 | Duplicates, leakage, single runs and qualitative-only explanation evaluation |

**Where Cascade-XID fits:** a confidence-gated cascade in which a calibrated,
fast detector handles most flows and only uncertain flows reach a local LLM. The
LLM is grounded with SHAP evidence and retrieved MITRE ATT&CK text, its output
is validated, and detection quality, cost, coverage and reliability are all
measured together. None of the 15 papers combines these (gaps G1–G7 together).

---

## 16.3 Primary objectives

Each objective lists the gaps it addresses, what "satisfied" means
(measurable), which experiment and code provide the evidence, and its status
today. A criterion counts as **satisfied** once it has been measured and
reported honestly, even if the hypothesis turns out to be wrong. A
negative result must be reported, never hidden.

### O1 — Leak-free, reproducible fast detection (Tier 1)

*Build and benchmark a fast Tier-1 detector on CICIDS2017 under a leak-free,
multi-seed protocol, including latency.* Gaps: G2, G10 (papers 1, 2, 4).

| # | Success criterion |
| --- | --- |
| O1.1 | Exact duplicates removed **before** splitting; scaler, imputer and class weights fitted on train only; test touched once (verified by tests) |
| O1.2 | RF, **XGBoost** and MLP compared on binary and multiclass tasks, 3 seeds, mean ± std |
| O1.3 | Macro-F1 and **per-class recall** reported (rare classes WebAttack, Botnet/Mirai, BruteForce called out) |
| O1.4 | Single-flow p50/p95 latency and batch throughput measured; the chosen model meets `tier1.selection.max_p95_latency_ms` (25 ms) or the fallback is reported |
| O1.5 | Model chosen on **validation**, never test |
| O1.6 | `destination_port` shortcut ablation reported |

Evidence: `make tier1-benchmark` → `reports/tier1_benchmark.json`; E1 (Tier-1 arm).
Current evidence: Benchmark, latency, per-class recall and port ablation are measured. See the O1 scorecard entry.

### O2 — Calibrated, confidence-gated escalation *(central objective)*

*Use the calibrated confidence of the Tier-1 detector to escalate only
uncertain flows, and show that this beats escalating at random.*
Gaps: G1, G3 (papers 4, 5, 7, 11).

| # | Success criterion |
| --- | --- |
| O2.1 | Calibration error (ECE, Brier, log loss) reported before and after calibration; calibrator fitted only on its designated split |
| O2.2 | Gate thresholds fitted on validation; test escalation rate inside the 5–15 % band (`gate.target_escalation_rate_*`) |
| O2.3 | **Error-capture rate**: share of Tier-1 mistakes that the gate escalates, reported per gate profile (p05/p10/p15) |
| O2.4 | **E3:** at the *same* escalation rate, confidence gating vs random escalation compared on error capture and final cascade quality, with 95 % bootstrap CIs. The claim "gating beats random" is made only if the CIs support it |
| O2.5 | Full cascade quality is at least not worse than Tier 1 alone (E1), with CIs |

Evidence: `make calibrate-*`, `make gate-*`, E1, E3.
Current evidence: Calibration and improved equal-count error capture are measured. Equal-attempt final quality did not establish an advantage, and the original override degraded binary macro-F1.

### O3 — Cost- and latency-aware use of the LLM

*Quantify how much LLM compute and latency gating saves compared with running
the LLM on every flow, and the trade-off against detection quality.*
Gaps: G1, G2 (papers 6, 8, 9, 10, 11, 12).

| # | Success criterion |
| --- | --- |
| O3.1 | LLM calls, prompt/output tokens and per-stage latency logged for every run (`reports/run_stats.json`) |
| O3.2 | **E2:** tokens per 1,000 flows, mean/p95 end-to-end latency and escalation rate for p05/p10/p15 |
| O3.3 | Comparison with an "LLM on every flow" baseline (measured on a random subsample, extrapolated, and labelled as such) |
| O3.4 | Cost-vs-macro-F1 Pareto figure; any money cost uses **stated** GPU-hour or token-price assumptions |

Evidence: E2, E3 (LLM-on-every-flow arm), `run_stats.json`.
Current evidence: E2 measures profile-level tokens and recorded latency. E3 measures the always-on subsample and extrapolates resource use. Monetary cost and exact token matching remain unmeasured.

### O4 — Grounded, ATT&CK-mapped, plain-language explanations

*For every escalated flow, produce a plain-English explanation, one MITRE
ATT&CK technique (or null) and a recommended action, grounded in SHAP evidence
and retrieved ATT&CK text.* Gaps: G4, G5, G6 (papers 5, 6, 7, 8, 12, 13, 14).

| # | Success criterion |
| --- | --- |
| O4.1 | Every Tier-2 record passes `OutputRecord` with explanation, `attack_technique` (valid ID or null), `recommended_action` and `evidence_used` |
| O4.2 | Every emitted technique ID exists in the local ATT&CK v20.0 bundle **and** appears in the retrieved passages (`llm.require_grounded_ids` enforced) |
| O4.3 | Retrieval quality on a **human-reviewed** query set: Recall@3 ≥ 0.70 (the project's existing flag threshold) or the shortfall reported |
| O4.4 | **E4 ablation:** full vs no-RAG vs no-SHAP vs neither, on classification correctness, ATT&CK accuracy and hallucinated-technique rate |
| O4.5 | **E6:** top-1 ATT&CK agreement against a human-verified lookup, overall and per class |

Evidence: E4, E6, `reports/retrieval_eval.json`.
Current evidence: Strict retrieval grounding is enforced. Provisional held-out Recall@3 is 4/30. E4 is complete on 30 common routed cases. ATT&CK mapping accuracy awaits independent review.

### O5 — Reliable and safe LLM output

*Measure and limit LLM failure modes inside the IDS pipeline, so that a bad
LLM answer can never silently become a final verdict.* Gaps: G7 (papers 6, 8,
14, 15).

| # | Success criterion |
| --- | --- |
| O5.1 | Strict JSON schema, KB-checked technique IDs, bounded retries (≤ 2) and a `Needs Human Review` fallback that keeps the Tier-1 verdict (tested) |
| O5.2 | Rates reported on real runs: malformed-output rate, retry rate, fallback rate, hallucinated-technique rate, explanation-number warnings |
| O5.3 | Fault injection (timeout, malformed JSON, invented ID) handled without crashing or emitting invalid records |
| O5.4 | Cached answers are invalidated whenever evidence changes (cache key covers the full prompt) |

Evidence: `tests/test_tier2.py`, E4, `run_stats.json`.
Current evidence: Fault tests cover strict validation and cache invalidation. Full-run retry and fallback rates are measured. The compact-prompt validation trial is a separate small non-test study.

### O6 — Behaviour on unseen (zero-day) attacks

*Test whether the gate escalates attack classes the detector never saw, and
how Tier 2 handles them.* Gaps: G8 (papers 2, 3, 15).

| # | Success criterion |
| --- | --- |
| O6.1 | Held-out classes absent from every training split (✅ `Other` + `Infiltration`, 47 rows) |
| O6.2 | **E5:** zero-day escalation rate compared with the overall escalation rate, with CIs (multiclass gate) |
| O6.3 | Tier-2 verdict on escalated zero-day flows (share flagged as malicious or for human review) |
| O6.4 | Small-sample limitation (47 rows) stated next to every E5 number |

Evidence: E5, `reports/gate_report.json` (`zeroday` block).
Current evidence: The withheld 47-flow evaluation and Tier-2 verdicts are measured.

### O7 — Local, private, reproducible system

*Run the entire pipeline on local hardware with an open-weight LLM and full
provenance.* Gaps: G9, G10 (papers 6, 9, 10).

| # | Success criterion |
| --- | --- |
| O7.1 | Tier 2 uses only a local open-weight model (Ollama); no flow data is sent to external services |
| O7.2 | One config, fixed seeds, pinned dependencies; every step is a Make target |
| O7.3 | Every report records config values and git commit; `make test` and `make lint` pass |
| O7.4 | A clean clone plus downloaded data can reproduce every reported number |

Current evidence: Local Ollama execution and clean-checkout aggregate replay are verified. Independent raw-data refitting and full generation replay are unmeasured.

### O8 — Usefulness to analysts (human evaluation)

*Check with people, not only metrics, that Tier-2 output is correct, clear and
actionable.* Gaps: G4, G10 (papers 6, 7, 8).

| # | Success criterion |
| --- | --- |
| O8.1 | **E7:** 50 balanced escalated cases exported with flow, SHAP, evidence and output |
| O8.2 | At least two raters score correctness, clarity and usefulness; inter-rater agreement reported |

Current evidence: Fifty blinded cases were exported from the frozen run. Two independent human rating sheets remain outstanding.

---

## 16.4 Secondary objectives (if time allows)

| # | Objective | Gap / paper |
| --- | --- | --- |
| S1 | Repeat O1–O3 on **CICIoT2023** to test generalisation across datasets | G8, G10 / 2 |
| S2 | SHAP explanations for multiclass and MLP Tier-1 models | G4 / 13 |
| S3 | Add curated, cited CVE passages to the knowledge base | G5 / 14 |
| S4 | Compare the gate with a FrugalGPT-style learned escalation scorer | G3 / 11 |

## 16.5 Explicitly out of scope

- Production deployment, live packet capture or online learning (cf. paper 3).
- Beating the published accuracy figures on CICIDS2017. Tier-1 accuracy is a
  means, not the contribution.
- Fine-tuning the LLM or training a CVE→ATT&CK classifier (cf. paper 14).
- Adversarial-evasion robustness (named as future work).

---

## 16.6 Traceability: objective → experiment → code → status

Final submission scorecard, December 1, 2026. **Met** means the stated evaluation criterion has evidence. **Partially met** means key criteria were verified and at least one remains open or failed. **Not met** records an observed shortfall. **Not measured** records an unevaluated objective.

| Objective | Status | Evidence and remaining criteria |
| --- | --- | --- |
| O1 · Tier-1 benchmark | Met | 18 fits, validation-based selection, class recall with intervals, validation latency, and destination-port ablation. [Training code](../src/tier1/train.py), [benchmark](../reports/tier1_benchmark.json), [class results](../reports/tier1_class_results.json), [port ablation](../reports/port_ablation.json). |
| O2 · Confidence gate | Partially met | p10 routed 9.97% and captured 433/436 errors versus 46/436 for random at equal routing volume. Equal-attempt final quality was inconclusive. The original override degraded binary macro-F1, so O2.5 failed. [Gate code](../src/gate/gate.py), [gate report](../reports/gate_report.json), [routing control](../reports/e3_error_capture.json), [E1](../reports/e1.json), [E3](../reports/e3.json). |
| O3 · LLM resources | Partially met | E2 reports observed tokens and cached batch timings plus a serial replay latency estimate. E3 reports the 48-flow always-on sample and extrapolation. A request failure lacked observed first-call tokens, leaving exact cost-matched quality unmeasured. Monetary cost is unmeasured. [Experiment code](../src/eval/experiments.py), [E2](../reports/e2.json), [E3](../reports/e3.json). |
| O4 · Grounded explanations and mapping | Not met | Schema and grounding checks run. Held-out Recall@3 was 4/30 on provisional labels, below the project threshold. E4 completed its paired ablation. E6 human-verified mapping accuracy remains unmeasured. [Retrieval code](../src/rag), [retrieval report](../reports/retrieval_eval.json), [E4](../reports/e4.json), [E6](../reports/e6.json). |
| O5 · Output reliability | Partially met | Validation, fallback, retry limits and cache invalidation were tested. Original frozen run had 181 fallbacks in 214 routes and emitted no technique IDs. The unsupported-ID rate therefore has no denominator in that run. [Validator](../src/tier2/validate.py), [full audit](../reports/tier2_reliability_full.json), [prompt comparison](../reports/prompt_comparison.json). |
| O6 · Unseen classes | Met | 25 of 47 withheld flows escalated and all 25 required review. The study characterizes routing and fallback on these two classes. [Experiment code](../src/eval/experiments.py), [E5](../reports/e5.json). |
| O7 · Local and reproducible | Partially met | Verified local Ollama inference, portable offline replay and clean-checkout regeneration of aggregate results. Independent raw-data refitting and full generation replay remain unmeasured. [Cascade](../src/pipeline/cascade.py), [runtime](../reports/ollama_runtime.json), [reproduction](../reports/review_clean_checkout.json). |
| O8 · Human usefulness | Partially met | Fifty blinded cases exported. Independent ratings and inter-rater agreement are unmeasured. [Rating code](../src/eval/rater_agreement.py), [E7](../reports/e7.json). |
| S1 · Cross-dataset generalization | Not measured | The final benchmark uses CICIDS2017. |
| S2 · Multiclass and MLP attribution | Partially met | Predicted-class Tree SHAP works on multiclass tree models. The MLP is a benchmark baseline and its attributions are unmeasured. |
| S3 · Curated CVE evidence | Met | One sourced CVE record is available. [Curated record](../data/kb/cve_curated.csv), [corpus metadata](../data/kb/attack_source.json). |
| S4 · Learned escalation policy | Not measured | E3 compares fixed gating and seeded random routing. |

## 16.7 How these objectives are used

1. **Every phase** names the objectives it advances in its `docs/PROGRESS.md`
   entry and updates the status lines above, appending changes rather than
   rewriting them.
2. **Before a phase is marked complete**, check that it hasn't weakened an
   already-met criterion (leakage, grounding, schema, local-only LLM).
3. **Final report:** every primary objective gets a results paragraph with the
   measured numbers, or "not measured" and the reason.
4. **Priority when time is short:** O2 (central claim) > O1 > O3 > O4 > O5 >
   O6 > O7 > O8.

## 16.8 Notes for the literature-review presentation

From the workbook's *Notes* sheet:

- Sr 14 (CVE2ATT&CK, [32]): the paper reports **1,813** annotated CVEs, not
  "18,000+" as the PPT and report say; best F1 is about 47.8 %.
- Sr 4 ([14]): the paper compares LR, NB, RF, KNN, DT and SVM against MLP, CNN
  and LSTM. **XGBoost is not evaluated**, and the abstract's "DL outperforms
  ML" wording conflicts with its results (RF and DT best).
- References [13], [14], [32] and [33] have no authors in the report; the
  workbook has filled them in. Add them to the report.
- [39] KLAGE authors ("Belcastro, L., et al.") were not independently verified.
