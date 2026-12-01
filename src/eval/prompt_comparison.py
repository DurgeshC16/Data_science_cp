"""Compare compact schema-guided Tier 2 against the original on non-test flows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.eval.experiments import _rate
from src.eval.port_ablation import paired_f1_interval
from src.gate.gate import escalate_mask, flow_tie_scores, uncertainty_scores
from src.pipeline.cascade import load_cascade_from_artifacts
from src.tier1.train import _git_commit, compute_metrics
from src.tier2.validate import Tier2Explainer, _cited_attack_ids


def _grounding_audit(samples: list[dict], cfg: Config) -> dict:
    """Count retrieved-evidence support among emitted IDs and warnings among accepted answers."""
    grounded = []
    numeric_warnings = []
    for sample in samples:
        parsed = sample["parsed_output"]
        technique = parsed["attack_technique"]
        if technique:
            grounded.append(
                technique["id"] in _cited_attack_ids(sample["evidence"]["passages"])
            )
        if not parsed["fallback_used"]:
            numeric_warnings.append(
                any(
                    w.startswith("explanation_cites_feature_values_not_in_input:")
                    for w in parsed["warnings"]
                )
            )
    return {
        "grounding_among_validated_ids": _rate(np.asarray(grounded), cfg),
        "numeric_warning_among_accepted": _rate(np.asarray(numeric_warnings), cfg),
    }


def evaluate(cfg: Config, count: int) -> None:
    """Use the same seeded naturally routed flows across both prompt versions."""
    if not 1 <= count <= cfg.eval.sample_cap:
        raise ValueError("Size must be positive and within eval.sample_cap")
    reports = PROJECT_ROOT / cfg.paths.reports
    private = reports / "private_runs" / "prompt_comparison"
    private.mkdir(parents=True, exist_ok=True)
    config = cfg.model_copy(deep=True)
    config.llm.cache_path = private / "response_cache.json"
    pipeline = load_cascade_from_artifacts(
        cfg.data.dataset, "p10", config=config, tier2_concurrency=1
    )
    pipeline.processed_input = True
    pipeline.capture_routing_details = True
    versions = {"original": "prompt_v1", "compact": "prompt_v2"}
    backends = {}
    configs = {}
    for arm, version in versions.items():
        variant = config.model_copy(deep=True)
        variant.llm.prompt_version = version
        backends[arm] = Tier2Explainer(config=variant)
        configs[arm] = variant
    result = {
        "git_commit": _git_commit(),
        "config": cfg.model_dump(mode="json"),
        "model": cfg.llm.model,
        "variants": {
            key: value.llm.model_dump(mode="json", exclude={"cache_path"})
            for key, value in configs.items()
        },
        "sample_selection": "Seeded uniform sampling from p10 escalations, without reading labels for selection",
        "scope": "Calibration split development and validation split confirmation. Latency includes contention from the parallel frozen run. Results do not change that run.",
        "splits": {},
    }
    for split in (cfg.gate.calibrator_fit_split, cfg.gate.threshold_fit_split):
        source = (
            PROJECT_ROOT / cfg.paths.processed / f"{cfg.data.dataset}_{split}.parquet"
        )
        columns = ["flow_id", *pipeline.model.feature_columns]
        frame = pd.read_parquet(source, columns=columns)
        probs = pipeline.calibrator.calibrate(
            pipeline.model.predict_proba(frame[pipeline.model.feature_columns])
        )
        scores = uncertainty_scores(probs, cfg.gate.entropy_base)
        gate = pipeline.gate_thresholds
        mask = escalate_mask(
            scores["max_probability"],
            scores["entropy"],
            gate["max_prob_threshold"],
            gate["entropy_threshold"],
            flow_tie_scores(frame["flow_id"], cfg.seed),
            gate.get("tie_cutoff", -1),
        )
        selected = frame.loc[mask].sample(
            n=min(count, int(mask.sum())), random_state=cfg.seed
        )
        del frame
        labels = pd.read_parquet(source, columns=["flow_id", "binary_label"]).set_index(
            "flow_id"
        )
        truth = labels.loc[selected["flow_id"], "binary_label"].to_numpy()
        split_result = {"n": len(selected), "arms": {}}
        accepted = {}
        for arm, explainer in backends.items():
            pipeline.tier2_explainer = explainer
            pipeline.run_stats_path = private / f"{split}_{arm}_stats.json"
            pipeline.sample_dir = private / f"{split}_{arm}_samples"
            records = pipeline.run_batch(selected.to_dict("records"))
            if any(r.tier_reached != 2 for r in records):
                raise ValueError(
                    "Prompt comparison routing differs from the frozen gate"
                )
            details = [pipeline.flow_details[r.flow_id] for r in records]
            first = np.asarray([d["tier1_verdict"] != "Normal" for d in details])
            base = np.where(first, "Attack", "Normal")
            final = np.asarray(
                [
                    "Normal" if r.final_classification == "Likely Benign" else "Attack"
                    for r in records
                ]
            )
            samples = [
                json.loads(
                    (pipeline.sample_dir / f"{r.flow_id}.json").read_text(
                        encoding="utf8"
                    )
                )
                for r in records
            ]
            actual_attempts = [m for sample in samples for m in sample["call_metrics"]]
            if not actual_attempts or all(m.get("error") for m in actual_attempts):
                raise RuntimeError(
                    "No successful local generation in the prompt comparison"
                )
            record_path = private / f"{split}_{arm}.jsonl"
            temporary = record_path.with_suffix(".jsonl.tmp")
            temporary.write_text(
                "".join(record.model_dump_json() + "\n" for record in records),
                encoding="utf8",
            )
            temporary.replace(record_path)
            accept = np.asarray(
                [not s["parsed_output"]["fallback_used"] for s in samples]
            )
            accepted[arm] = accept
            classes = ["Normal", "Attack"]
            split_result["arms"][arm] = {
                "accepted": _rate(accept, cfg),
                "retry": _rate(np.asarray([s["attempts"] > 1 for s in samples]), cfg),
                "prompt_tokens": sum(m["prompt_tokens"] for m in actual_attempts),
                "output_tokens": sum(m["output_tokens"] for m in actual_attempts),
                "measured_attempts": len(actual_attempts),
                "latency_ms_mean": float(
                    np.mean([m["latency_ms"] for m in actual_attempts])
                ),
                "classification_override": compute_metrics(truth, final, classes),
                "explanation_first_retains_tier1": compute_metrics(
                    truth, base, classes
                ),
                "override_minus_retained_f1_ci": paired_f1_interval(
                    truth, final, base, classes, cfg
                ),
                "new_errors_from_overrides": int(
                    ((base == truth) & (final != truth)).sum()
                ),
                "errors_corrected_by_overrides": int(
                    ((base != truth) & (final == truth)).sum()
                ),
                "validated_ids": sum(r.attack_technique is not None for r in records),
                **_grounding_audit(samples, cfg),
            }
        diff = accepted["compact"].astype(int) - accepted["original"].astype(int)
        boot = (
            np.random.default_rng(cfg.seed)
            .choice(diff, (cfg.eval.bootstrap_resamples, len(diff)))
            .mean(axis=1)
        )
        tail = (1 - cfg.eval.confidence_level) / 2
        split_result["compact_minus_original_acceptance_ci"] = np.quantile(
            boot, [tail, 1 - tail]
        ).tolist()
        result["splits"][split] = split_result
        (reports / "prompt_comparison.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--routed-per-split", type=int, required=True)
    args = parser.parse_args()
    evaluate(load_config(args.config), args.routed_per_split)
