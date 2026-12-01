"""Compare observed first responses and validated verdicts on the real 200-flow pilot."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import Config, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.eval.port_ablation import paired_f1_interval
from src.schema import OutputRecord
from src.tier1.train import _git_commit, compute_metrics

_ID = re.compile(r"(?<![A-Za-z0-9])T\d{4}(?:\.\d{3})?(?![\d.])")


def evaluate(cfg: Config) -> None:
    """Score the first actual response without retries, and the served verdict for the same flows."""
    reports = PROJECT_ROOT / cfg.paths.reports
    stats = json.loads((reports / "run_stats_real200.json").read_text(encoding="utf8"))
    if stats["backend"] != "ollama":
        raise ValueError("real Ollama responses required")
    records = [
        OutputRecord.model_validate_json(line)
        for line in (reports / "private_runs/real200.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    if len(records) != stats["total_flows"] or len({r.flow_id for r in records}) != len(
        records
    ):
        raise ValueError("incomplete or duplicate records")
    index = {}
    with (PROJECT_ROOT / cfg.rag.passages_path).open(encoding="utf8") as f:
        for line in f:
            doc = json.loads(line)
            index[doc["document_id"]] = set(_ID.findall(doc["text"]))
            if doc.get("technique_id"):
                index[doc["document_id"]].add(doc["technique_id"])
    first, served = [], []
    proposed = unsupported = missing = 0
    first_valid_verdict = 0
    for r in records:
        accepted = r.final_classification
        raw_verdict = accepted
        if r.tier_reached == 2:
            sample = json.loads(
                (reports / "tier2_samples/real200" / f"{r.flow_id}.json").read_text(
                    encoding="utf8"
                )
            )
            try:
                raw = json.loads(sample["raw_outputs"][0])
            except (IndexError, ValueError):
                raw = None
            raw_verdict = raw.get("classification") if isinstance(raw, dict) else None
            first_valid_verdict += int(
                raw_verdict
                in ("Likely Benign", "Likely Malicious", "Needs Human Review")
            )
            raw_id = raw.get("attack_technique") if isinstance(raw, dict) else None
            if raw_id is not None:
                proposed += 1
                ids = set(_ID.findall(json.dumps(raw_id)))
                cited = set().union(*(index[p] for p in r.evidence_used))
                if not ids:
                    missing += 1
                elif not ids.issubset(cited):
                    unsupported += 1
        first.append(
            "Normal" if raw_verdict in ("Normal", "Likely Benign") else "Attack"
        )
        served.append("Normal" if accepted in ("Normal", "Likely Benign") else "Attack")
    frame = pd.read_parquet(
        PROJECT_ROOT / cfg.paths.processed / stats["input_name"],
        columns=["flow_id", "binary_label"],
    )
    truth = (
        frame.set_index("flow_id")
        .loc[[r.flow_id for r in records], "binary_label"]
        .to_numpy()
    )
    first, served = np.asarray(first), np.asarray(served)
    classes = ["Normal", "Attack"]
    result = {
        "git_commit": _git_commit(),
        "config": cfg.model_dump(mode="json"),
        "source": "run_stats_real200.json",
        "n_flows": len(records),
        "escalated": stats["escalated"],
        "first_recognized_verdicts": first_valid_verdict,
        "first_non_null_technique_fields": proposed,
        "fields_without_a_recognizable_id": missing,
        "fields_citing_ids_absent_from_retrieved_evidence": unsupported,
        "first_response_binary": compute_metrics(truth, first, classes),
        "served_binary": compute_metrics(truth, served, classes),
        "paired_served_minus_first_macro_f1_ci": paired_f1_interval(
            truth, served, first, classes, cfg
        ),
        "interpretation": "Offline replay of original first responses; raw strings are inspected for IDs even when their JSON field type would fail validation. Human review and unavailable verdicts count as flagged. No human mapping accuracy is inferred.",
    }
    (reports / "e4_validator_pilot.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    evaluate(load_config(parser.parse_args().config))
