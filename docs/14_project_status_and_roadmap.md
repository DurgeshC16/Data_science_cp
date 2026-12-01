# 14. Project status and roadmap

The tables below preserve the November 14 planning baseline. Subsequent work
completed the benchmark, calibrated the gate, and evaluated the local LLM on
the pilot, the frozen 2,000-flow sample, and the unseen-class split. Current
measurements and outstanding criteria are in the [submission results](../reports/submission.md)
and [objective scorecard](16_research_objectives.md#166-traceability-objective--experiment--code--status).

Snapshot taken on **2026-11-14** by reading the code, `docs/PROGRESS.md`, the
generated reports and the files on disk, and by running `make test`
(169 passed) and `ruff` (all checks passed).

## 14.1 Where each part stands

Legend: ✅ done and verified on real data · 🟡 code done, real-data run pending ·
⛔ blocked · ⬜ not started

| # | Component | Code | Real-data status |
| --- | --- | --- | --- |
| 0 | Scaffold, config, schema, Makefile, rules | ✅ | — |
| 1 | Loader + EDA (CICIDS2017) | ✅ | ✅ full EDA on 2,830,743 rows (`reports/eda_cicids2017.md`) |
| 2 | Preprocessing, splits, zero-day holdout | ✅ | ✅ 2,522,362 rows after cleaning, 70 features, 47 zero-day rows (`reports/split_summary.md`) |
| 3 | Tier-1 benchmark (RF / XGBoost / MLP × binary / multiclass × 3 seeds) | ✅ | 🟡 **interrupted** — one model saved, no `tier1_benchmark.json` |
| 4 | Calibration + confidence gate | ✅ | 🟡 waits on step 3 |
| 5 | SHAP explainer + ATT&CK lookup | ✅ (binary trees only) | 🟡 feature dictionary empty; lookup not human-verified |
| 6 | ATT&CK knowledge base + retrieval | ✅ | ✅ index built (1,133 chunks, 706 techniques); retrieval quality provisional and poor |
| 7 | Tier-2 LLM explainer | ✅ (mock-tested) | ⛔ Ollama not installed/running |
| 8 | Cascade + CLI + Streamlit demo | ✅ (synthetic tests) | ⛔ needs steps 3, 4, 7 and a raw-feature input CSV |
| 9 | Experiments E1–E7 (`src/eval`) | ⬜ | ⬜ |
| 10 | Final report | 🟡 draft with TODOs | ⬜ |
| — | CICIoT2023 (optional) | ✅ loader/label map | ⬜ not downloaded |

### Uncommitted work in the working tree

At the start of this pass, `git status` showed modified
`configs/config.yaml` (dataset + zero-day classes), `src/data/loader.py`
(`U+FFFD` label fix), `tests/test_loader.py`, `docs/PROGRESS.md`, and untracked
`reports/eda_cicids2017.md`, `reports/split_summary.{md,json}`. These are the
real-data Phase 1–2 results and should be committed.

## 14.2 Issues found during this review

Verified by reading code and artifacts; none of these is fixed yet.

| # | Severity | Issue | Evidence | Effect |
| --- | --- | --- | --- | --- |
| 1 | High | **Benchmark cannot resume.** Results are written only at the very end; an interruption loses all tuning and metrics. | `src/tier1/train.py::run_benchmark`; the 2026-10-20 run left only one `.joblib` | The longest step must be restarted from scratch |
| 2 | High | **Task choice is implicit.** Selection compares binary and multiclass candidates in one pool. | `select_default_model` | Binary will likely win → Tier-1 records get no ATT&CK tag; but SHAP only works for binary trees. Needs a deliberate decision. |
| 3 | Medium | **Duplicate column not dropped.** Loader checks `fwd_header_length_1`, real name is `fwd_header_length.1`. Unit test uses the wrong name, so it passes. | `src/data/loader.py` ~L296, `models/cicids2017_features.json`, EDA r = 1.0000 | Duplicate feature; SHAP credit split between two identical columns |
| 4 | Medium | **Grounding not enforced.** `llm.require_grounded_ids` is never read; non-retrieved IDs only warn. | `src/tier2/validate.py` | Contradicts the AGENTS.md Tier-2 contract |
| 5 | Medium | **Tier-2 cache key too narrow.** Hashes flow + prompt version + model, not SHAP/passages. | `make_cache_key` | E4 ablations and KB changes would reuse stale answers |
| 6 | Medium | **No raw-feature export for evaluation.** Processed splits are scaled; the cascade expects raw columns and scales them itself. | `data/processed/*.parquet` values are z-scores | No way yet to run the cascade on the real test / zero-day split |
| 7 | Medium | **Empty feature dictionary.** | `configs/feature_dictionary.yaml` | Retrieval queries and prompts contain `… (meaning TODO)`; hurts retrieval |
| 8 | Medium | **Retrieval quality is poor** (dense Recall@3 = 0.15, unreviewed queries). | `reports/retrieval_eval.md` | Tier 2 may get irrelevant passages |
| 9 | Low | Gate band may be unreachable with isotonic-calibrated, highly confident trees (tied scores). | reasoning, not observed | `make gate-*` could stop with an error |
| 10 | Low | Unused config keys: `rag.min_score`, `shap.background_samples`, `shap.max_display_features`, `eval.bootstrap_resamples`, `llm.require_grounded_ids`; `tier1.model` still a placeholder. | grep over `src/` | Misleading configuration |
| 11 | Low | `llm.backend: llamacpp` accepted by config but not implemented. | `Tier2Explainer.__init__` | Fails at runtime if selected |
| 12 | Info | `destination_port` shortcut not yet ablated. | `reports/split_summary.md` | Generalisation claims must wait |

## 14.3 Roadmap (proposed next steps)

Every phase below serves the objectives O1–O8 in
[16_research_objectives.md](16_research_objectives.md): A/B → O1, C → O2,
D → O4/O5/O7, E → O2/O3/O4/O5/O6/O8, F → O1.6/S1.

Ordered so each phase unblocks the next. Estimated effort is rough.

### Phase A — Housekeeping and correctness fixes (small, ~½ day)

1. Commit the pending real-data Phase 1–2 work and these docs.
2. Fix issue 3 (drop `fwd_header_length.1`), add a regression test that uses
   the real pandas-mangled name, re-run `make load-cicids2017` →
   `make preprocess-cicids2017` (69 features expected).
3. Decide issue 2: which task the cascade serves. Suggested: add an explicit
   `pipeline.task` (or `tier1.selection.task`) so the champion is chosen
   **within** one task; keep both tasks in the benchmark for reporting.

### Phase B — Make the Tier-1 benchmark finish (~1 day + compute)

1. Add checkpoint/resume: save each tuning study and each final run to a
   partial JSON as it completes; skip finished items on restart.
2. Make the compute budget fit a 16-core / 16 GB laptop, e.g. optionally tune
   on a seeded stratified subsample of train (final fits still on full train)
   and/or reduce MLP epochs. Record any protocol change as a decision.
3. Run in the background with a log file; then set `tier1.model` from
   `chosen_default`.

### Phase C — Calibration and gate on real data (~½ day + compute)

1. `make calibrate-cicids2017`, `make gate-cicids2017`.
2. Check the band was reached (issue 9); if not, decide and document a remedy.
3. Replace the gate placeholders with fitted values; append measured ECE,
   thresholds, escalation and error-capture rates to `docs/PROGRESS.md`.

### Phase D — Tier-2 readiness (~1–2 days)

1. Install Ollama, pull `llama3.1:8b` (or chosen tag), smoke-test one call.
2. Fill `configs/feature_dictionary.yaml` for every feature from the
   CICFlowMeter / dataset documentation, citing the source.
3. Enforce `llm.require_grounded_ids` (issue 4) and widen the cache key to a
   hash of the full prompt (issue 5), with tests.
4. Human-review `configs/attack_lookup.yaml` and `data/kb/retrieval_eval.csv`;
   then improve retrieval (e.g. restrict to network-observable techniques,
   re-rank, better query wording) and re-measure on a held-out reviewed set.
5. Add a `make export-flows` step that writes raw-feature CSVs for the test and
   zero-day splits by `flow_id` (issue 6).
6. First real cascade run on a small capped sample; inspect JSONL,
   `run_stats.json` and save samples to `reports/tier2_samples/`.

### Phase E — Evaluation suite (~2–3 days + LLM compute)

1. Implement `src/eval/` with bootstrap CIs and Make targets `e1` … `e7`.
2. Priority: **E1 + E3** (central claim, random-escalation control), then E2,
   E5, E4 (after cache fix), E6 (after lookup review), E7 (needs raters).
3. Each writes `reports/e<N>_*.json` + figures; update `reports/results.md`.

### Phase F — Robustness (optional)

1. `destination_port` ablation.
2. CICIoT2023 as a second dataset.
3. SHAP for multiclass / MLP models.

### Phase G — Write-up

Replace every TODO in `reports/draft_report.md` with measured numbers and
citations; refresh `reports/expectations_audit.md`.

## 14.4 Decisions needed from the project owner

1. Which task should the deployed cascade use — binary or multiclass? (issue 2)
2. Is tuning on a subsample of train acceptable to make the benchmark
   tractable, or should the full-data protocol be kept with a longer run?
3. Which local LLM tag to use, and can Ollama be installed on this machine?
4. Who will human-review the ATT&CK lookup, the retrieval queries and (for E7)
   rate explanations?
