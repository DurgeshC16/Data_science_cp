# 8. Knowledge base and retrieval (RAG)

RAG = **Retrieval-Augmented Generation**: before asking the LLM, look up
relevant reference text and put it into the prompt. This grounds the answer in
real MITRE ATT&CK descriptions instead of the model's memory, and gives the
validator a list of technique IDs the answer is allowed to use.

## 8.1 Source data

| Source | File | Status |
| --- | --- | --- |
| MITRE ATT&CK Enterprise, STIX 2.1 bundle, **v20.0** | `data/kb/enterprise-attack.json` | downloaded 2026-10-19 from the official `mitre-attack/attack-stix-data` GitHub release; size 55,271,014 bytes; SHA-256 recorded in `data/kb/attack_source.json` |
| Curated CVE descriptions | `data/kb/cve_curated.csv` | **template only** — three `EXAMPLE-DO-NOT-USE` rows, which the builder skips. No CVE is indexed. |

CVE rows must be copied from a cited authoritative source; they are never
written from memory (AGENTS.md rule 6). Columns: `cve_id, description,
affected_product, related_attack_class`.

## 8.2 Building the index (`make kb-build`, `src/rag/build_kb.py`)

1. **Parse** every `attack-pattern` object in the bundle (techniques and
   sub-techniques). Revoked and deprecated objects are skipped. Kept fields:
   ATT&CK ID, name, tactics, platforms, description and detection guidance.
2. **Chunk** the text into ~`rag.chunk_tokens` (300) token pieces with
   `rag.overlap_tokens` (50) overlap. Each chunk repeats the technique's ID,
   name, tactics and platforms at the top, so a chunk is understandable on its
   own. Example header:

   ```
   ATT&CK technique <ID>: <Name>
   Tactics: <…>
   Platforms: <…>
   ```

3. **Embed** each chunk with `sentence-transformers/all-MiniLM-L6-v2`
   (384-dimensional vectors, normalised).
4. **Index** the vectors in a FAISS inner-product index (= cosine similarity
   on normalised vectors).
5. **Save** `models/kb_index/faiss.index` and `models/kb_index/documents.jsonl`
   (one JSON line of text + metadata per chunk, with a `document_id` such as
   `attack:<technique>:<chunk>`).
6. **Evaluate** retrieval (unless `--skip-evaluation`) and write
   `reports/retrieval_eval.{json,md}`.

Measured build result (`data/kb/attack_source.json`): **1,133 chunks**
covering **706 unique technique IDs**, 0 CVE documents.

## 8.3 Searching (`src/rag/retriever.py`)

`KnowledgeRetriever(config).retrieve(query, k, mode)`:

| Mode | How it scores |
| --- | --- |
| `dense` (used by the cascade) | cosine similarity between the query embedding and every chunk |
| `hybrid` | `alpha × dense + (1 − alpha) × BM25`, each min-max normalised; `alpha = rag.hybrid_alpha` (0.5) |

Each result contains `text`, `technique_id`, `cve_id`, `score` and metadata
(`source_type`, `name`, `tactics`, `platforms`, `document_id`). The cascade
asks for `rag.top_k` (5) passages per escalated flow.

Try one query by hand:

```bash
python -m src.rag.retriever --query "network flow, to port 22, high total_fwd_packets" --k 5 --mode dense
```

## 8.4 How good is retrieval right now?

`data/kb/retrieval_eval.csv` holds **60** SHAP-style queries with expected
technique IDs taken from `configs/attack_lookup.yaml`. **Every row is marked
`needs_review=true`** — the queries and labels have not been checked by a
human, so the numbers below are provisional.

Measured (`reports/retrieval_eval.md`):

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Dense | 0.0333 | 0.1500 | 0.3667 | 0.1225 |
| Hybrid | 0.0000 | 0.1000 | 0.1500 | 0.0544 |

Dense Recall@3 is far below the project's 0.70 flag threshold. Likely reasons
and fixes (from the report and from reading the code):

- ATT&CK prose describes adversary *behaviour* ("adversaries may…"), while the
  queries are *flow statistics* ("high packets per second"). There is a
  vocabulary gap.
- The feature dictionary is empty, so real cascade queries contain raw names
  like `flow_bytes_s (meaning TODO)` that match nothing in ATT&CK.
- 706 techniques are indexed, most of them host-based (Windows injection,
  credential dumping…) and irrelevant to network-flow evidence. Filtering to
  network-observable techniques, or re-ranking, could help.
- Candidate fixes: human-review the eval set; fill the feature dictionary;
  add sourced detection-guidance text; try a different embedding model or
  chunk size — tuned on a held-out, reviewed query set only.

## 8.5 Status

| Item | Status |
| --- | --- |
| ATT&CK v20.0 download with checksum | done |
| Parse / chunk / embed / FAISS index | done (1,133 chunks) |
| Dense + hybrid retriever, eval report | done |
| Human review of the 60 eval queries | **not done** |
| CVE curation | **not done** (0 documents) |
| Retrieval quality | provisional and poor (dense Recall@3 = 0.15) |
