"""Audit real Tier-2 generations against local sample records and run counters."""

from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.eval.outcomes import paired_errors
from src.eval.port_ablation import paired_f1_interval
from src.config import Config, DEFAULT_CONFIG_PATH, load_config
from src.schema import OutputRecord
from src.tier2.validate import _cited_attack_ids
from src.tier1.train import _git_commit


def audit(
    cfg: Config, stats_path: Path, samples: Path, records: Path, dest: Path
) -> None:
    """Write aggregate reliability metrics for one completed real-model run."""
    stats = json.loads(stats_path.read_text(encoding="utf8"))
    if stats["backend"] != "ollama":
        raise ValueError("a real Ollama run is required")
    flows = [
        OutputRecord.model_validate_json(s)
        for s in records.read_text(encoding="utf8").splitlines()
    ]
    routed = [r for r in flows if r.tier_reached == 2]
    if len(flows) != stats["total_flows"] or len(routed) != stats["escalated"]:
        raise ValueError("record counts differ from run telemetry")
    attempts, latencies, valid, retries, fallback, grounded = [], [], [], [], [], []
    numeric_warnings = []
    tokens_by_flow = {}
    explanations = {}
    reasons = Counter()
    ids = {}
    with cfg.rag.passages_path.open(encoding="utf8") as handle:
        for line in handle:
            doc = json.loads(line)
            ids[doc["document_id"]] = _cited_attack_ids([doc])
    for flow in routed:
        sample = json.loads(
            (samples / f"{flow.flow_id}.json").read_text(encoding="utf8")
        )
        parsed = sample["parsed_output"]
        explanations[flow.flow_id] = parsed["tier1_verdict"]
        retries.append(sample["attempts"] > 1)
        fallback.append(parsed["fallback_used"])
        for raw in sample["raw_outputs"]:
            try:
                valid.append(isinstance(json.loads(raw), dict))
            except ValueError:
                valid.append(False)
        if not parsed["fallback_used"]:
            numeric_warnings.append(
                any(
                    w.startswith("explanation_cites_feature_values_not_in_input:")
                    for w in parsed["warnings"]
                )
            )
        if parsed["fallback_used"]:
            text = "\n".join(parsed["warnings"])
            for field in (
                "explanation",
                "attack_technique",
                "classification",
                "confidence",
                "recommended_action",
            ):
                if f"\n{field}\n" in text:
                    reasons[field] += 1
        if flow.attack_technique:
            # Look up retrieved document ids in the local index sidecar.
            grounded.append(
                any(flow.attack_technique in ids[p] for p in flow.evidence_used)
            )
        tokens_by_flow[flow.flow_id] = [
            sum(m[key] for m in sample["call_metrics"])
            for key in ("prompt_tokens", "output_tokens")
        ]
        for m in sample["call_metrics"]:
            attempts.append(m)
            if m["latency_ms"] is not None:
                latencies.append(m["latency_ms"])
    rng = np.random.default_rng(cfg.seed)

    def rate(values: list[bool]) -> dict:
        if not values:
            return {"n": 0, "rate": "not measured", "ci": "not measured"}
        n, p = len(values), float(np.mean(values))
        draws = rng.binomial(n, p, cfg.eval.bootstrap_resamples) / n
        tail = (1 - cfg.eval.confidence_level) / 2
        return {
            "n": n,
            "count": sum(values),
            "rate": p,
            "ci": np.quantile(draws, [tail, 1 - tail]).tolist(),
        }

    result = {
        "git_commit": _git_commit(),
        "config": cfg.model_dump(mode="json"),
        "source_run": stats_path.name,
        "n_flows": len(flows),
        "n_escalated": len(routed),
        "n_attempts": len(attempts),
        "returned_json_object": rate(valid),
        "retry": rate(retries),
        "fallback": rate(fallback),
        "grounding_among_emitted_ids": rate(grounded),
        "final_validation_error_fields": dict(reasons),
        "latency_ms_mean": float(np.mean(latencies)) if latencies else "not measured",
        "latency_ms_p95": float(np.percentile(latencies, 95))
        if latencies
        else "not measured",
        "prompt_tokens": sum(a["prompt_tokens"] for a in attempts),
        "output_tokens": sum(a["output_tokens"] for a in attempts),
    }
    # Join the original records to their labels without rerunning the model.
    labels = pd.read_parquet(
        cfg.paths.processed / stats["input_name"],
        columns=["flow_id", "multiclass_label", "binary_label"],
    ).set_index("flow_id")
    labels = labels.loc[[r.flow_id for r in flows]]
    before = np.asarray(
        [explanations.get(r.flow_id, r.final_classification) for r in flows]
    )
    after = np.asarray(
        [
            "Normal"
            if r.final_classification == "Likely Benign"
            else base
            if r.final_classification == "Likely Malicious" and base != "Normal"
            else r.final_classification
            for r, base in zip(flows, before)
        ]
    )
    binary_truth = labels["binary_label"].to_numpy()
    before_binary, after_binary = [
        np.where(pred == "Normal", "Normal", "Attack") for pred in (before, after)
    ]
    tasks = {}
    for task, truth, base, final in (
        ("binary", binary_truth, before_binary, after_binary),
        ("multiclass", labels["multiclass_label"].to_numpy(), before, after),
    ):
        observed = sorted(set(truth))
        tasks[task] = {
            "classes_present_in_sample": observed,
            "error_changes": paired_errors(truth, base, final),
            "tier1_accuracy": rate(list(map(bool, base == truth))),
            "cascade_accuracy": rate(list(map(bool, final == truth))),
            "tier1_macro_f1": float(
                f1_score(truth, base, labels=observed, average="macro", zero_division=0)
            ),
            "cascade_macro_f1": float(
                f1_score(
                    truth, final, labels=observed, average="macro", zero_division=0
                )
            ),
        }
    tasks["binary"]["paired_cascade_minus_tier1_f1_ci"] = paired_f1_interval(
        binary_truth, after_binary, before_binary, ["Normal", "Attack"], cfg
    )
    result["pilot_detection"] = tasks
    result["malformed_or_non_object_among_returned_outputs"] = rate(
        [not v for v in valid]
    )
    result["numeric_value_warning_among_accepted_explanations"] = rate(numeric_warnings)
    result["unsupported_among_emitted_technique_ids"] = rate([not g for g in grounded])
    # Include the zero-token Tier-1 flows and keep retries together in each draw.
    per_flow = np.asarray([tokens_by_flow.get(r.flow_id, [0, 0]) for r in flows])
    token_draws = rng.integers(
        len(flows), size=(cfg.eval.bootstrap_resamples, len(flows))
    )
    intervals = np.quantile(
        1000 * per_flow[token_draws].mean(axis=1),
        [(1 - cfg.eval.confidence_level) / 2, (1 + cfg.eval.confidence_level) / 2],
        axis=0,
    )
    result["original_generation_per_1000_flows"] = {
        key: {
            "estimate": float(1000 * per_flow[:, j].mean()),
            "ci": intervals[:, j].tolist(),
        }
        for j, key in enumerate(("prompt_tokens", "output_tokens"))
    }
    dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    for name in ("stats", "samples", "records", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    audit(cfg, args.stats, args.samples, args.records, args.out)
