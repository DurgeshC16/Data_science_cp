"""Measure the full-test error-capture control at the frozen gate's exact escalation count."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Config, load_config
from src.gate.gate import escalate_mask, flow_tie_scores, uncertainty_scores
from src.pipeline.cascade import select_gate_thresholds
from src.tier1.calibrate import calibrator_path, load_calibrator
from src.tier1.train import _git_commit, trained_model_from_artifact


def run(cfg: Config) -> None:
    """Freeze a stratified E3 sample and estimate paired capture differences counting Tier-1 errors."""
    reports = PROJECT_ROOT / cfg.paths.reports
    gate = json.loads((reports / "gate_report.json").read_text(encoding="utf8"))
    bench = json.loads((reports / "tier1_benchmark.json").read_text(encoding="utf8"))
    choice = bench["chosen_default"]
    (row,) = [
        r
        for r in bench["runs"]
        if all(choice[k] == r[k] for k in choice) and r["seed"] == cfg.tier1.seeds[0]
    ]
    family, task, seed = row["family"], row["task"], row["seed"]
    model = trained_model_from_artifact(
        PROJECT_ROOT / row["model_path"], task, family, seed
    )
    cal = load_calibrator(
        calibrator_path(
            PROJECT_ROOT / cfg.paths.models, cfg.data.dataset, task, family, seed
        )
    )
    (fitted,) = [
        r
        for r in gate["runs"]
        if (r["family"], r["task"], r["seed"]) == (family, task, seed)
    ]
    t = select_gate_thresholds(fitted, "p10")
    frame = pd.read_parquet(
        PROJECT_ROOT / cfg.paths.processed / f"{cfg.data.dataset}_test.parquet"
    )
    sample, _ = train_test_split(
        frame,
        train_size=cfg.eval.sample_cap,
        random_state=cfg.seed,
        stratify=frame["multiclass_label"],
    )
    private = reports / "private_runs" / "e3"
    private.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(private / "frozen_sample.parquet", index=False)
    prob = cal.calibrate(model.predict_proba(frame[model.feature_columns]))
    u = uncertainty_scores(prob, cfg.gate.entropy_base)
    mask = escalate_mask(
        u["max_probability"],
        u["entropy"],
        t["max_prob_threshold"],
        t["entropy_threshold"],
        flow_tie_scores(frame["flow_id"], cfg.seed),
        t["tie_cutoff"],
    )
    random = np.zeros(len(frame), dtype=bool)
    rng = np.random.default_rng(cfg.seed)
    random[rng.choice(len(frame), int(mask.sum()), replace=False)] = True
    wrong = (
        np.asarray(model.labels)[prob.argmax(axis=1)]
        != frame["multiclass_label"].to_numpy()
    )
    diff = mask[wrong].astype(int) - random[wrong].astype(int)
    boot = rng.choice(diff, (cfg.eval.bootstrap_resamples, len(diff))).mean(axis=1)
    tail = (1 - cfg.eval.confidence_level) / 2
    result = {
        "git_commit": _git_commit(),
        "config": cfg.model_dump(mode="json"),
        "n": len(mask),
        "errors": int(wrong.sum()),
        "escalations_per_policy": int(mask.sum()),
        "gate_captured": int(mask[wrong].sum()),
        "random_captured": int(random[wrong].sum()),
        "gate_minus_random_capture": float(diff.mean()),
        "gate_minus_random_capture_ci": np.quantile(boot, [tail, 1 - tail]).tolist(),
        "scope": "Routing only, conditional on this seeded random control and the frozen fitted model. Final quality and token cost evaluated separately.",
    }
    (reports / "e3_error_capture.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    run(load_config(parser.parse_args().config))
