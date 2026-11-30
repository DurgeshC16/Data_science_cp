"""Refit the selected multiclass detector without destination port and compare on test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.config import Config, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.tier1.train import (
    _git_commit,
    compute_metrics,
    fit_model,
    load_processed_splits,
    trained_model_from_artifact,
)


def paired_f1_interval(
    truth: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    classes: list[str],
    config: Config,
) -> list[float]:
    """Return a paired row-bootstrap interval for macro-F1(first) minus macro-F1(second)."""
    mapping = {label: i for i, label in enumerate(classes)}
    if set(truth) - set(classes):
        raise ValueError("scoring classes must cover all true labels")
    abstention = len(classes)
    outside = bool((set(first) | set(second)) - set(classes))
    n = len(classes) + int(outside)
    codes = [
        np.fromiter((mapping.get(v, abstention) for v in col), dtype=int)
        for col in (truth, first, second)
    ]
    counts = np.bincount(np.ravel_multi_index(codes, (n, n, n)), minlength=n**3)
    draws = np.random.default_rng(config.seed).multinomial(
        len(truth), counts / len(truth), size=config.eval.bootstrap_resamples
    )
    tables = draws.reshape(-1, n, n, n)

    def f1(confusion: np.ndarray) -> np.ndarray:
        denom = confusion.sum(axis=1) + confusion.sum(axis=2)
        numer = 2 * confusion.diagonal(axis1=1, axis2=2)
        return np.divide(
            numer, denom, out=np.zeros_like(numer, dtype=float), where=denom > 0
        )[:, : len(classes)].mean(axis=1)

    tail = (1 - config.eval.confidence_level) / 2
    return np.quantile(
        f1(tables.sum(axis=3)) - f1(tables.sum(axis=2)), [tail, 1 - tail]
    ).tolist()


def run(config: Config) -> None:
    """Fit the port ablation with frozen model parameters and write both arms' scores."""
    reports = PROJECT_ROOT / config.paths.reports
    benchmark = json.loads(
        (reports / "tier1_benchmark.json").read_text(encoding="utf8")
    )
    dataset = benchmark["dataset"]
    choice = benchmark["chosen_default"]
    seed = config.tier1.seeds[0]
    (original,) = [
        r
        for r in benchmark["runs"]
        if all(r[k] == v for k, v in choice.items()) and r["seed"] == seed
    ]
    family, task = choice["family"], choice["task"]
    splits = load_processed_splits(dataset, config)
    model = trained_model_from_artifact(
        PROJECT_ROOT / original["model_path"], task, family, seed
    )
    columns = model.feature_columns.copy()
    columns.remove("destination_port")

    def features(split: str) -> np.ndarray:
        return np.ascontiguousarray(
            splits.frames[split][columns].to_numpy(dtype=np.float32)
        )

    fitted = fit_model(
        family,
        features("train"),
        splits.target("train", task),
        features("val"),
        splits.target("val", task),
        model.labels,
        columns,
        original["params"],
        config,
        seed=seed,
        task=task,
    )
    baseline = model.predict(splits.features("test"))
    predictions = fitted.predict(features("test"))
    truth = splits.target("test", task)
    result = {
        "dataset": dataset,
        "git_commit": _git_commit(),
        "seed": seed,
        "config": config.model_dump(mode="json"),
        "chosen_default": choice,
        "params": original["params"],
        "with_port": compute_metrics(truth, baseline, model.labels),
        "without_port": compute_metrics(truth, predictions, model.labels),
        "with_minus_without_macro_f1_ci": paired_f1_interval(
            truth, baseline, predictions, model.labels, config
        ),
    }
    (reports / "port_ablation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    run(load_config(parser.parse_args().config))
