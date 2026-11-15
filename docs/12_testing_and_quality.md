# 12. Testing, quality checks and project rules

## 12.1 Running the checks

```bash
make test     # .venv python -m pytest   (config: pytest.ini → testpaths=tests, pythonpath=., -q)
make lint     # ruff check src tests
```

Result on 2026-11-14 (this documentation pass): **169 passed**, `ruff check
src tests app` → **All checks passed**. Warnings come from third-party
libraries (SHAP colour-map and SciPy L-BFGS-B deprecations) and are not
project failures.

## 12.2 What the tests cover

All tests use small **synthetic fixtures** shaped like the real on-disk
artifacts. They prove that code paths behave correctly; their numbers are
**never** dataset results.

| File | Tests | What it checks |
| --- | ---: | --- |
| `test_smoke.py` | 6 | directory layout, config loads with seed 42, `OutputRecord` round-trip and rejection of invalid values, every requirement pinned with `==`, Makefile exposes required targets |
| `test_loader.py` | 41 | column normalisation, CICIDS2017 quirks (spaces, dashes, `U+FFFD`, inf, casing), `DataNotFoundError`, label-map coverage and taxonomy |
| `test_preprocess.py` | 21 | split disjointness, class proportions preserved, zero-day rows absent from modelling splits, scaler/imputer fitted on train only, dedupe before split, identifier/constant column removal, weights-only imbalance handling, artifact round-trip, report contents |
| `test_tier1.py` | 20 | duplicate `flow_id` rejection, hand-computed metrics, fit/predict/save/load for RF, XGBoost and MLP, latency/throughput, **tuning never sees test** (test labels corrupted → same result), trial/budget bounds, mean ± std, both selection branches, inference-thread pinning, CLI exit codes |
| `test_calibrate.py` | 18 | hand-computed ECE/Brier/log loss, isotonic improves over-confident scores, identity handling, round-trip **and loading in a separate process**, calibrator independent of test |
| `test_gate.py` | 16 | thresholds land in band, unreachable band fails, deterministic thresholds, OR semantics, error-capture accounting, zero-day scoring, raw vs calibrated mode, missing-artifact exit codes |
| `test_explain.py` | 6 | SHAP top-3 with direction and magnitude, train-only percentiles, query building, lookup flags, rejection of unsupported models, timing helper |
| `test_rag.py` | 6 | chunk overlap, STIX → chunks keep technique identity, CVE template rows not indexed, eval set ≥ 40 rows tied to lookup candidates, hand-computed recall/MRR |
| `test_tier2.py` | 7 | valid JSON parsed, broken JSON retried twice then fallback, unknown ID rejected, timeout fallback, warnings for non-retrieved IDs and unseen numbers, cache key, prompt contents |
| `test_cascade.py` | 3 | synthetic normal / SYN-flood-like / ambiguous-SMB-like routing, vectorised batches and exact schema, gate-profile selection |
| `test_demo.py` | 1 | Streamlit app renders with no data and no artifacts |
| `conftest.py` | — | shared synthetic processed-split builder and tiny benchmark runner |

## 12.3 What is *not* tested yet

- Anything on real CICIDS2017 data beyond load / EDA / preprocess.
- A real Ollama model.
- E1–E7 evaluation code (it does not exist yet).
- The `fwd_header_length.1` duplicate-column case (the loader test uses a
  different column name than the one produced on real data — see doc 04).

## 12.4 The project rules (from `AGENTS.md`)

Every change, by a human or an AI agent, must follow these:

1. **Fixed seeds** — all randomness uses `seed: 42` from the config.
2. **No data leakage** — fit on train; calibrate / threshold on val (or the
   calibration split); report on test once.
3. **Everything configurable and runnable** — no hard-coded paths, seeds,
   thresholds or model names; every script reachable from a Make target.
4. **Every experiment writes metrics JSON** to `reports/<name>.json` with
   config values and git commit.
5. **Type hints and docstrings** on all public functions, classes, methods.
6. **Never fabricate** numbers, metrics, citations, ATT&CK or CVE IDs. Unmeasured
   means "not measured".
7. **Stop instead of faking** — if something can't be done here, record it in
   `docs/PROGRESS.md` and stop.
8. **Progress is append-only** — every phase appends to `docs/PROGRESS.md`.
9. **Small, verifiable steps** — `make test` and `make lint` must pass before a
   phase is marked complete.

## 12.5 Contributing checklist

- [ ] Read `AGENTS.md` and the latest `docs/PROGRESS.md` entry.
- [ ] New settings go in `configs/config.yaml` **and** the typed model in
      `src/config.py`.
- [ ] New step → new Make target.
- [ ] New output → JSON report with config + git commit.
- [ ] Tests added; `make test` and `make lint` pass.
- [ ] Append a `docs/PROGRESS.md` entry (done / decisions / metrics / open
      issues / verification).
- [ ] If `OutputRecord` changes: update `AGENTS.md`, `src/schema.py` and the
      tests in the same change.
