"""Compare a candidate embedding model and technique chunk sizes on frozen dev queries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Config, load_config
from src.rag.build_kb import build_documents
from src.rag.retriever import _git_commit, _metric_summary


def compare(cfg: Config, model_path: Path, chunk_sizes: list[int]) -> None:
    """Score local candidate weights and chunk sizes on the original development split."""
    reports = PROJECT_ROOT / cfg.paths.reports
    original = json.loads((reports / "retrieval_eval.json").read_text(encoding="utf8"))
    query_path = PROJECT_ROOT / cfg.rag.retrieval_eval_path
    if hashlib.sha256(query_path.read_bytes()).hexdigest() != original["query_sha256"]:
        raise ValueError("query set differs from the frozen evaluation")
    with query_path.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    queries = [
        dict(
            query=rows[i]["query"],
            expected_ids=rows[i]["expected_technique_ids"].split(";"),
        )
        for i in original["dev_row_indices"]
    ]
    model = SentenceTransformer(str(model_path), device="cpu")
    vectors = model.encode([q["query"] for q in queries], normalize_embeddings=True)
    metrics = {}
    for size in chunk_sizes:
        variant = cfg.model_copy(deep=True)
        variant.rag.chunk_tokens = size
        documents, metadata = build_documents(variant)
        corpus = model.encode(
            [p["text"] for p in documents],
            batch_size=cfg.rag.embedding_batch_size,
            normalize_embeddings=True,
        )
        orders = np.argsort(-(vectors @ corpus.T), axis=1)
        ranked = []
        for order in orders:
            unique = {}
            for i in order[:20]:
                doc = documents[i]
                unique.setdefault(doc["technique_id"] or doc["cve_id"], doc)
            ranked.append(list(unique.values())[:5])
        metrics[str(size)] = _metric_summary(queries, ranked)
    result = {
        "git_commit": _git_commit(),
        "config": cfg.model_dump(mode="json"),
        "weights": model_path.name,
        "weights_sha256": hashlib.sha256(
            (model_path / "model.safetensors").read_bytes()
        ).hexdigest(),
        "bundle_sha256": metadata["bundle_sha256"],
        "split": "development only",
        "dev_row_indices": original["dev_row_indices"],
        "metrics": metrics,
    }
    (reports / "retrieval_embedding_dev.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--chunk-sizes", required=True, type=int, nargs="+")
    args = parser.parse_args()
    compare(load_config(args.config), args.model_path, args.chunk_sizes)
