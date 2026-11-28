"""Derive class-conditional recall intervals from the frozen benchmark confusion counts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Config, load_config
from src.tier1.train import _git_commit


def summarize(cfg: Config) -> None:
    """Write served-seed class recall intervals and three-seed variability from benchmark JSON."""
    reports = PROJECT_ROOT / cfg.paths.reports
    source = json.loads((reports / "tier1_benchmark.json").read_text(encoding="utf8"))
    chosen = source["chosen_default"]
    group = [r for r in source["runs"] if all(r[k] == v for k, v in chosen.items())]
    (run,) = [r for r in group if r["seed"] == cfg.tier1.seeds[0]]
    rng = np.random.default_rng(cfg.seed)
    tail = (1 - cfg.eval.confidence_level) / 2
    per_class = {}
    for name, metrics in run["test"]["per_class"].items():
        n = metrics["support"]
        recall = metrics["recall"]
        draws = rng.binomial(n, recall, cfg.eval.bootstrap_resamples)
        across = [r["test"]["per_class"][name]["recall"] for r in group]
        per_class[name] = {
            "support": n,
            "served_seed_recall": recall,
            "served_seed_recall_ci": (
                np.quantile(draws / n, [tail, 1 - tail]).tolist()
                if n
                else "not measured"
            ),
            "three_seed_mean_recall": float(np.mean(across)),
            "three_seed_sd_recall": float(np.std(across, ddof=1)),
        }
    conf = np.asarray(run["test"]["confusion_matrix"]["matrix"])
    n = conf.sum()
    draws = rng.multinomial(
        n, conf.flatten() / n, size=cfg.eval.bootstrap_resamples
    ).reshape(-1, *conf.shape)
    diagonal = draws.diagonal(axis1=1, axis2=2)
    denom = draws.sum(axis=1) + draws.sum(axis=2)
    f1 = np.divide(
        2 * diagonal, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0
    )
    report = {
        "git_commit": _git_commit(),
        "source": "tier1_benchmark.json",
        "config": cfg.model_dump(mode="json"),
        "chosen_default": chosen,
        "served_seed": run["seed"],
        "served_test_macro_f1": run["test"]["macro_f1"],
        "served_test_macro_f1_ci": np.quantile(
            f1.mean(axis=1), [tail, 1 - tail]
        ).tolist(),
        "per_class": per_class,
        "interval_method": "Percentile bootstrap of empirical confusion counts. Recall conditions on class support.",
    }
    (reports / "tier1_class_results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    summarize(load_config(parser.parse_args().config))
