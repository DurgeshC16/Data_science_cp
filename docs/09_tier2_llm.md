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
carrying the telemetry available at failure time. The live backend is Ollama.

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
| The ID appears in the retrieved passages | retry with `llm.require_grounded_ids: true` |
| Numbers in the explanation that are not in the flow / SHAP input | **warning only** (`explanation_cites_feature_values_not_in_input:…`) |

After the last failed attempt, a safe fallback is returned:
`classification = "Needs Human Review"`, `confidence = "Low"`, no technique,
the original Tier-1 verdict preserved, `fallback_used = true`.

## 9.5 Caching

- The SHA-256 key incorporates the flow, SHAP values, retrieved passages,
  index hash, prompt version, model, generation settings and validation options.
- Stored in `llm.cache_path` (`models/tier2_cache.json`) with raw outputs,
  parsed output, attempts and call metrics.
- Writes are merged under a lock and replaced atomically, so concurrent
  escalations do not overwrite each other.
- A cache hit sets `llm_invoked = false` in the final record (the LLM was not
  actually called this time).

## 9.6 Decision policy and scoring

The frozen experiment evaluated overwrites with `Likely Benign`, `Likely
Malicious` and `Needs Human Review`. Binary scoring counts human review as an
alert. The live dashboard defaults to explanation-first and preserves the
Tier-1 class while showing the suggestion and review status separately. The
final numeric confidence is Tier 1's calibrated confidence. Tier-2 confidence
appears separately as a categorical judgment.

## 9.7 Status

| Item | Status |
| --- | --- |
| Local model | `llama3.1:8b` verified live and used in real end-to-end runs |
| Reliability and resource telemetry | [Frozen audit](../reports/tier2_reliability_full.json) and [compact-prompt validation trial](../reports/prompt_comparison.json) |
| Original override quality | Binary macro-F1 declined on the 2,000-flow sample. [E1](../reports/e1.json). |
| Raw and parsed responses | Local evaluation files in the ignored `reports/tier2_samples/` and `reports/private_runs/` folders |
