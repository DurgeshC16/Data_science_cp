# 9. Tier 2: the local LLM explainer

Tier 2 runs only on escalated flows. It turns the flow, the SHAP evidence and
the retrieved ATT&CK passages into a structured, validated analyst answer.

Code: `src/tier2/` — `llm_backend.py`, `prompt.py`, `validate.py`.

## 9.1 Step by step

```
flow (identifiers and labels removed) ─┐
top-3 SHAP features ───────────────────┼─► build_prompt (prompt_v1)
top-5 retrieved passages ──────────────┘          │
                                                  ▼
                           cache lookup (SHA-256 key) ── hit ──► cached answer
                                                  │ miss
                                                  ▼
                           Ollama /api/generate (JSON mode, temperature 0)
                                                  │
                                                  ▼
                           validate_answer ── ok ──► ValidatedTier2Output ─► cache
                                  │ fails
                                  ▼
                           retry with a "fix your JSON" note (max 2 retries)
                                  │ still failing
                                  ▼
                           fallback: "Needs Human Review" (keeps Tier-1 verdict)
```

## 9.2 Backends (`llm_backend.py`)

| Class | Purpose |
| --- | --- |
| `LLMBackend` | abstract interface: `model_name`, `generate(prompt) -> BackendResponse` |
| `OllamaBackend` | HTTP `POST {llm.base_url}/api/generate`, non-streaming, `format: json`, `temperature = llm.temperature` (0.0), `num_predict = llm.max_tokens` (512), timeout `llm.timeout_seconds` (120 s) |
| `MockBackend` | deterministic canned responses for tests only |

Every call records prompt tokens, output tokens (Ollama's counts, or a
whitespace estimate if missing) and latency. Failures raise `BackendCallError`
carrying the same telemetry. `llm.backend: llamacpp` is accepted by the config
but **not implemented**.

## 9.3 The prompt (`prompt.py`, version `prompt_v1`)

In short, the model is told:

> You are a SOC analyst assistant. A network flow was flagged as uncertain by
> an ML detector. Flow details: {flow}. Top contributing features: {shap}.
> Reference context (MITRE ATT&CK / CVE): {passages}. Using **only** the flow
> details and the reference context, respond in JSON with:
> `classification` (Likely Benign / Likely Malicious / Needs Human Review),
> `explanation` (3–4 plain-English sentences), `attack_technique` (single best
> ID and name, or null), `confidence` (Low / Medium / High),
> `recommended_action` (one concrete next step).

Before prompting, the cascade removes `flow_id`, every label column and any
column matching the identifier regexes from the flow, so the LLM cannot see the
answer or memorise hosts.

The prompt version is stored with every result and is part of the cache key,
so changing the template means bumping `PROMPT_VERSION`.

## 9.4 Validation (`validate.py`)

The LLM's output is treated as untrusted. `validate_answer` checks:

| Check | On failure |
| --- | --- |
| Valid JSON | retry |
| Exact schema (`Tier2Answer`, no extra keys, allowed enum values) | retry |
| Explanation has 3–4 sentences | retry |
| `attack_technique.id` has the shape `T####` / `T####.###` | retry |
| The ID exists in the local ATT&CK KB | retry |
| The name matches the KB's canonical name for that ID | retry |
| The ID appears in the retrieved passages | **warning only** (`attack_technique_not_in_retrieved_passages`) |
| Numbers in the explanation that are not in the flow / SHAP input | **warning only** (`explanation_cites_feature_values_not_in_input:…`) |

After the last failed attempt, a safe fallback is returned:
`classification = "Needs Human Review"`, `confidence = "Low"`, no technique,
the original Tier-1 verdict preserved, `fallback_used = true`.

## 9.5 Caching

- Key = SHA-256 of `{flow, prompt_version, model}`.
- Stored in `llm.cache_path` (`models/tier2_cache.json`) with raw outputs,
  parsed output, attempts and call metrics.
- Writes are merged under a lock and replaced atomically, so concurrent
  escalations do not overwrite each other.
- A cache hit sets `llm_invoked = false` in the final record (the LLM was not
  actually called this time).

## 9.6 Known gaps (verified by reading the code)

1. **Grounding is softer than the contract.** `AGENTS.md` says Tier-2 IDs
   "must appear in the retrieved text", and `configs/config.yaml` has
   `llm.require_grounded_ids: true` — but no code reads that setting. An ID
   that exists in ATT&CK but was not retrieved only adds a warning.
2. **The cache key ignores SHAP features and passages.** Changing retrieval,
   the KB or the SHAP explainer — or running the E4 "no RAG" / "no SHAP"
   ablations — would return stale cached answers for the same flow. The key
   should include the full prompt (or a hash of it).
3. **Two vocabularies.** Tier 2 classifies as `Likely Benign / Likely
   Malicious / Needs Human Review`, while Tier 1 uses class names (`Normal`,
   `DoS`, …). Evaluation needs an explicit mapping (e.g. "Needs Human Review"
   counted as flagged, as `reports/results.md` proposes).
4. **Categorical confidence is not converted.** The final `OutputRecord`
   keeps the calibrated Tier-1 numeric confidence; the LLM's Low/Medium/High is
   kept only in the detailed Tier-2 output. This is a deliberate decision
   (no invented mapping) but should be documented in any report.

## 9.7 Status

| Item | Status |
| --- | --- |
| Backend, prompt, validator, retries, cache, fallback | implemented and unit-tested with `MockBackend` |
| Ollama installed / model pulled | **no** — `localhost:11434` not reachable |
| Real-model latency, token counts, answer quality | **not measured** |
| Sample outputs in `reports/tier2_samples/` | none yet |
