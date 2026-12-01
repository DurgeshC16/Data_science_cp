# Retrieval evaluation

- ATT&CK version: `20.0`
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Evaluation queries: 60 (all require human review)

| Development mode | Recall@1 | Recall@3 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| dense | 0.0333 | 0.1667 | 0.5000 | 0.1511 |
| hybrid | 0.0000 | 0.1333 | 0.2000 | 0.0689 |
| dense_unique | 0.0333 | 0.2333 | 0.5333 | 0.1789 |
| hybrid_unique | 0.0000 | 0.1333 | 0.3000 | 0.0922 |

Held-out dense_unique Recall@3: 0.1333 on 30 unreviewed queries.

## Flag: held-out Recall@3 below 0.70

- Review expected technique IDs and query wording with a human; all supplied rows are explicitly unverified.
- Add sourced ATT&CK detection guidance or curated CVE passages relevant to the query vocabulary.
- Tune chunk size/overlap and embedding model using a held-out, human-reviewed query set.
- Compare hybrid results and inspect false negatives before changing retrieval thresholds.
