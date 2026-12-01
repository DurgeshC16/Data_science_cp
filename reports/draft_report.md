# Cascade-XID report draft

CICIDS2017 Tier-1, calibration, routing, retrieval and zero-day measurements are
available alongside the 200-flow pilot and the completed frozen 2,000-flow real-generation evaluation. Independent human evaluations remain outstanding. [Experiment results](results.md)

## Implementation

Cascade-XID has code for leakage-safe data preprocessing, Tier-1 model
benchmarking, probability calibration, a confidence gate, Tier-1 Tree SHAP for
binary and multiclass tree models, static ATT&CK candidate lookup, a local ATT&CK retrieval
index, strict Tier-2 output validation, and batch/streaming cascade orchestration.
See `src/data/`, `src/tier1/`, `src/gate/`, `src/explain/`, `src/rag/`,
`src/tier2/`, and `src/pipeline/cascade.py`.

Each output retains the calibrated Tier-1 probability, including when Tier 2
changes a classification or requests review. Tier 2 supplies a separate
categorical confidence. Calibration of the final Tier-2 verdict is unmeasured.
[Serving implementation](../src/pipeline/cascade.py)

## Experimental Setup

CICIDS2017 yielded 69 features, 1,513,389 training rows, 252,231 validation
rows, 252,232 calibration rows and 504,463 test rows. The separate zero-day
holdout contains 47 flows. [Split summary](split_summary.json)

During the resumed frozen-sample run, Ollama 0.31.1 served the 8B Q4_K_M
model with a 4,096-token context on a 6 GiB RTX 3050 Laptop GPU. The snapshot
includes the loaded weight digest and GPU allocation. [Runtime provenance](ollama_runtime.json).

The local ATT&CK source metadata records ATT&CK v20.0 (`data/kb/attack_source.json`,
`reports/retrieval_eval.json`). The retrieval evaluation currently uses an
unreviewed candidate query set; see `reports/retrieval_eval.json`.

## Results

### Detection, cost, baselines, ablations and zero-day evaluation

The served XGBoost model scored 0.96933 test macro-F1 (95% CI 0.96512 to
0.97343). Without port it scored 0.96682. The calibrated p10 gate captured
433 of 436 errors and escalated 50,318 of 504,463 test flows. The small
zero-day holdout had 25 escalations among 47 flows. [Class results](tier1_class_results.json),
[port ablation](port_ablation.json) and [gate report](gate_report.json).

The real-generation run on 200 flows produced 13 human-review fallbacks among 14
escalated cases. Binary macro-F1 fell from 1.0000 to 0.9350 on this sample when review counted as flagged. Equal escalation count alone cannot establish equal token
cost or improved final classification. [Tier-2 audit](tier2_reliability.json).

Replaying first responses without the validator on those 200 flows gave binary
macro-F1 0.9581. The validated policy scored 0.9350, a paired change of
-0.0231 (95% bootstrap CI -0.0527 to 0.0000). Ten of the fourteen escalations
initially proposed an ID present in the retrieved evidence. Correctness of
those mappings requires human review. [Validator replay](e4_validator_pilot.json).

### Retrieval

Four retrieval variants were compared on 30 development queries. Ranking the
top 20 dense candidates and retaining one passage per technique achieved 7/30
Recall@3 (23.3%, bootstrap 95% CI 10.0 to 40.0%). With that choice frozen, it
achieved 4/30 on held-out queries (13.3%, 95% CI 3.3 to 26.7%). All expected
labels await review. The historical evaluation had already reported aggregate
performance across this query pool. [Retrieval evaluation](retrieval_eval.json)

### ATT&CK mapping and human evaluation

E6 mapping accuracy and E7 human ratings/inter-rater agreement are **not
measured** (`reports/results.md`). The current label-to-technique table is
explicitly draft and requires human verification (`configs/attack_lookup.yaml`).

## Discussion

The available retrieval run is negative: hybrid retrieval scored below dense
retrieval on its current provisional query set (`reports/retrieval_eval.json`).
That set is unreviewed, so the result motivates query/label review and a rerun;
it does not establish which retrieval method is generally superior.

At equal escalation count the gate captured 433 of the 436 test errors,
compared with 46 for random routing. The paired gain in error capture was
88.76 percentage points (95% CI 85.77 to 91.51). On the frozen sample, equal-attempt final-quality comparison was inconclusive. Exact token matching is unmeasured because a first-call request failure lacked observed token counts. [E3 routing control](e3_error_capture.json) and [E3 quality](e3.json).

## Threats to Validity and Limitations

- This is a research prototype. CICIDS2017 labels and capture-specific ports limit external validity.
- The zero-day split contains 47 flows. The port ablation measures within-capture sensitivity. Generalization beyond CICIDS2017 remains unmeasured.
- ATT&CK accuracy requires reviewed mappings and query labels. The KB contains one sourced CVE record. [Corpus metadata](../data/kb/attack_source.json)
- Human-rated quality and monetary cost remain unmeasured.

## Data sources

The retrieval corpus uses the Enterprise ATT&CK release identified by its SHA-256 digest in the corpus metadata. The curated CVE record includes its authoritative source URL. [ATT&CK provenance](../data/kb/attack_source.json) and [CVE source record](../data/kb/cve_curated.csv).

<!-- frozen experiment measurements start -->
## Frozen-sample experiment measurements

### E1 on 2,000 test flows

| Arm | Routed | Binary macro-F1 | 95% CI for difference from Tier 1 | Exact multiclass accuracy |
| --- | ---: | ---: | ---: | ---: |
| full | 10.70% | 0.8947 | -0.1197 to -0.0878 | 90.90% |

| Arm | Tier-1 errors corrected | Errors introduced |
| --- | ---: | ---: |
| full | 0 | 134 |

[E1 measurements](e1.json)

### E2 on 2,000 test flows

Every profile used one generation attempt per escalation.

| Gate | Escalated | Input + output tokens per 1,000 flows | Mean / p95 batch response time (s) | Cache hits |
| --- | ---: | ---: | ---: | ---: |
| p05 | 4.80% | 152,530 | 0.92 / 1.32 | 96 |
| p10 | 10.70% | 338,532 | 1.73 / 2.54 | 214 |
| p15 | 15.40% | 488,246 | 208.32 / 295.73 | 229 |

Timing includes cache hits. Token counts include the original calls for replayed answers. Monetary cost is not measured.
p05 serial replay estimate, mean / p95 batch latency 244.92 / 372.52 s. This adds recorded backend call time for cache hits.
p10 serial replay estimate, mean / p95 batch latency 552.34 / 833.83 s. This adds recorded backend call time for cache hits.
p15 serial replay estimate, mean / p95 batch latency 793.69 / 1082.61 s. This adds recorded backend call time for cache hits.

[E2 measurements](e2.json)

### E3 on 2,000 test flows

| Arm | Routed | Binary macro-F1 | 95% CI for difference from Tier 1 | Exact multiclass accuracy |
| --- | ---: | ---: | ---: | ---: |
| full | 10.70% | 0.8947 | -0.1197 to -0.0878 | 90.90% |
| random | 10.70% | 0.8936 | -0.1222 to -0.0880 | 91.00% |
| always_on_random_subsample | 2.40% | 0.9709 | -0.0366 to -0.0189 | 98.15% |

| Arm | Tier-1 errors corrected | Errors introduced |
| --- | ---: | ---: |
| full | 0 | 134 |
| random | 0 | 136 |
| always_on_random_subsample | 0 | 32 |

The paired 95% interval for gated minus random binary macro-F1 at equal escalation count was -0.0193 to +0.0206.
Exact token-matched quality is not measured. missing observed first-call token counts

[E3 measurements](e3.json)

### E4 on 2,000 test flows

| Arm | Routed | Binary macro-F1 | 95% CI for difference from Tier 1 | Exact multiclass accuracy |
| --- | ---: | ---: | ---: | ---: |
| full | 1.50% | 0.9852 | -0.0202 to -0.0068 | 98.80% |
| no_shap | 1.50% | 0.9921 | -0.0116 to -0.0009 | 99.25% |
| no_rag | 1.50% | 0.9946 | -0.0089 to +0.0017 | 99.65% |
| neither | 1.50% | 0.9928 | -0.0119 to -0.0000 | 99.60% |

| Arm | Tier-1 errors corrected | Errors introduced |
| --- | ---: | ---: |
| full | 0 | 15 |
| no_shap | 1 | 8 |
| no_rag | 2 | 6 |
| neither | 2 | 8 |

[E4 measurements](e4.json)

The blinded export contains 50 escalated cases. Human ratings are recorded separately. [E7 measurements](e7.json)
<!-- frozen experiment measurements end -->
