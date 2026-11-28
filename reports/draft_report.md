# Cascade-XID report draft

**Draft status:** empirical claims are incomplete. The experiment matrix in
`reports/results.md` has not been measured on real data. Unsupported claims are
marked TODO rather than inferred from tests or synthetic fixtures.

## Implementation

Cascade-XID has code for leakage-safe data preprocessing, Tier-1 model
benchmarking, probability calibration, a confidence gate, Tier-1 Tree SHAP for
binary and multiclass tree models, static ATT&CK candidate lookup, a local ATT&CK retrieval
index, strict Tier-2 output validation, and batch/streaming cascade orchestration.
See `src/data/`, `src/tier1/`, `src/gate/`, `src/explain/`, `src/rag/`,
`src/tier2/`, and `src/pipeline/cascade.py`.

The Tier-2 response keeps its categorical confidence separate; the final
`OutputRecord` retains the calibrated Tier-1 numeric confidence. This policy is
implemented in `src/pipeline/cascade.py`; TODO: decide whether this confidence
semantics is appropriate for the final report.

## Experimental Setup

CICIDS2017 yielded 69 features, 1,513,389 training rows, 252,231 validation
rows, 252,232 calibration rows and 504,463 test rows. The separate zero-day
holdout contains 47 flows. [Split summary](split_summary.json)

The local ATT&CK source metadata records ATT&CK v20.0 (`data/kb/attack_source.json`,
`reports/retrieval_eval.json`). The retrieval evaluation currently uses an
unreviewed candidate query set; see `reports/retrieval_eval.json`.

## Results

### Detection, cost, baselines, ablations and zero-day evaluation

E1–E5 results are **not measured**. This includes binary/multiclass detection
quality, gate-profile cost and latency, LLM-every-flow and random-escalation
baselines, Tier-2 ablations, and zero-day holdout quality. The experiment status
table and reasons are in `reports/results.md`.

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

The central detection claim—that confidence gating improves on random
escalation at equal cost—is **not established** because E1 and E3 are not
measured (`reports/results.md`). TODO: discuss the measured result, including
negative findings, after the held-out experiments are run.

## Threats to Validity and Limitations

- This is a research prototype. CICIDS2017 labels and capture-specific ports limit external validity.
- The zero-day split contains 47 flows. Port shortcut sensitivity remains unmeasured.
- ATT&CK accuracy requires reviewed mappings and query labels. The KB contains one sourced CVE record. [Corpus metadata](../data/kb/attack_source.json)
- Tier-2 flow quality, GPU-hour cost and human ratings remain unmeasured.

## References

No external literature references have been added to this draft. TODO: add only
verified, cited sources when the project authors provide/approve the report
bibliography.
