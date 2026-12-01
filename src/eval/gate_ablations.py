"""Measure E3 calibration and gate routing variants without calling Tier 2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.eval.experiments import _rate, _sample
from src.gate.gate import (
    escalate_mask,
    fit_thresholds,
    flow_tie_scores,
    uncertainty_scores,
)
from src.tier1.calibrate import fit_calibrator
from src.tier1.train import TrainedModel, _git_commit, trained_model_from_artifact


def routing_ablations(cfg: Config, frame: pd.DataFrame, model: TrainedModel) -> dict:
    """Fit each variant on designated splits and report routing on the frozen frame."""
    ids = frame["flow_id"].to_numpy()
    truth = frame["multiclass_label"].to_numpy()
    labels = model.labels
    cfg_gate = cfg.gate
    raw_by_split = {}
    fit_rows = {}
    for split in (cfg_gate.calibrator_fit_split, cfg_gate.threshold_fit_split):
        rows = pd.read_parquet(
            PROJECT_ROOT / cfg.paths.processed / f"{cfg.data.dataset}_{split}.parquet",
            columns=[*model.feature_columns, "flow_id", "multiclass_label"],
        )
        raw_by_split[split] = model.predict_proba(rows[model.feature_columns])
        fit_rows[split] = rows[["flow_id", "multiclass_label"]].copy()
        del rows
    raw_sample = model.predict_proba(frame[model.feature_columns])
    ablations = {}
    fit_split = cfg_gate.calibrator_fit_split
    val_split = cfg_gate.threshold_fit_split
    val_ties = flow_tie_scores(fit_rows[val_split]["flow_id"], cfg.seed)
    test_ties = flow_tie_scores(ids, cfg.seed)
    for method in ("none", "isotonic", "sigmoid"):
        cal = fit_calibrator(
            raw_by_split[fit_split],
            fit_rows[fit_split]["multiclass_label"],
            labels,
            method,
            cfg.data.dataset,
            model.task,
            model.family,
            model.seed,
            fit_split,
        )
        val_scores = uncertainty_scores(
            cal.calibrate(raw_by_split[val_split]), cfg_gate.entropy_base
        )
        sample_probabilities = cal.calibrate(raw_sample)
        test_scores = uncertainty_scores(sample_probabilities, cfg_gate.entropy_base)
        wrong = np.asarray(labels)[sample_probabilities.argmax(axis=1)] != truth
        for variant in ("either", "confidence", "entropy"):

            def inputs(scores: dict) -> tuple[np.ndarray, np.ndarray]:
                top, entropy = scores["max_probability"], scores["entropy"]
                # Using the monotone complement for the other side preserves the single-score policy.
                if variant == "confidence":
                    return top, -top
                if variant == "entropy":
                    return -entropy, entropy
                return top, entropy

            t = fit_thresholds(
                *inputs(val_scores),
                cfg_gate.target_escalation_rate_min,
                cfg_gate.target_escalation_rate_max,
                cfg_gate.grid_steps,
                val_ties,
            )
            routed = escalate_mask(
                *inputs(test_scores),
                t["max_prob_threshold"],
                t["entropy_threshold"],
                test_ties,
                t["tie_cutoff"],
            )
            ablations[f"{method}_{variant}"] = {
                "calibration_fit_split": fit_split,
                "gate_fit_split": val_split,
                "gate_fit_escalation": t["achieved_rate"],
                "test_accuracy": _rate(~wrong, cfg),
                "escalation": _rate(routed, cfg),
                "error_capture": _rate(routed[wrong], cfg),
            }
    return ablations


def evaluate(cfg: Config) -> None:
    """Write aggregate routing and error-capture rates for the served model."""
    reports = PROJECT_ROOT / cfg.paths.reports
    benchmark = json.loads(
        (reports / "tier1_benchmark.json").read_text(encoding="utf8")
    )
    choice = benchmark["chosen_default"]
    seed = cfg.tier1.seeds[0]
    (row,) = [
        item
        for item in benchmark["runs"]
        if item["seed"] == seed and all(item[k] == v for k, v in choice.items())
    ]
    model = trained_model_from_artifact(
        PROJECT_ROOT / row["model_path"], row["task"], row["family"], seed
    )
    frozen = reports / "private_runs/e3/frozen_sample.parquet"
    frame = pd.read_parquet(frozen) if frozen.exists() else _sample(cfg, "test")
    result = {
        "git_commit": _git_commit(),
        "config": cfg.model_dump(mode="json"),
        "n": len(frame),
        "routing_ablations": routing_ablations(cfg, frame, model),
    }
    (reports / "e3_gate_ablations.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    evaluate(load_config(parser.parse_args().config))
