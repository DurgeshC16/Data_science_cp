"""Compute paired human-rater agreement for the blinded E7 cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.config import Config, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.tier1.train import _git_commit


def score(config: Config, review_prefix: bool = False) -> None:
    """Read paired E7 sheets and write ordinal agreement with case-bootstrap intervals."""
    folder = PROJECT_ROOT / config.paths.reports
    name = "e7_review" if review_prefix else "e7"
    private = folder / "private_runs" / name
    keys = ["correctness", "clarity", "usefulness"]
    sheets = [pd.read_csv(private / f"rater_{name}.csv") for name in ("a", "b")]
    reference = pd.read_csv(private / "blinded_rating_sheet.csv")
    case_columns = [name for name in reference.columns if name not in keys]
    original = reference[case_columns].sort_values("case").reset_index(drop=True)
    for sheet in sheets:
        if not set(case_columns).issubset(sheet.columns):
            raise ValueError("A rating sheet is missing the original case evidence")
        compared = sheet[case_columns].sort_values("case").reset_index(drop=True)
        if not compared.equals(original):
            raise ValueError(
                "Both ratings must preserve the cases in the blinded source sheet"
            )
    merged = sheets[0].merge(
        sheets[1], on="case", validate="one_to_one", suffixes=("_a", "_b")
    )
    if any(set(s["case"]) != set(merged["case"]) for s in sheets):
        raise ValueError("both raters must score the same blinded cases")
    results = {}
    rng = np.random.default_rng(config.seed)
    for key in keys:
        pair = merged[[key + "_a", key + "_b"]].apply(pd.to_numeric, errors="raise")
        if pair.isna().any().any() or not pair.isin(range(1, 6)).all().all():
            raise ValueError(
                "each rater must complete all three 1-5 ratings on each case"
            )
        values = pair.to_numpy()

        def kappa(data: np.ndarray) -> float:
            if np.unique(data).size == 1:
                return float("nan")
            return float(
                cohen_kappa_score(
                    data[:, 0], data[:, 1], weights="linear", labels=[1, 2, 3, 4, 5]
                )
            )

        estimates = [
            kappa(values[rng.integers(len(values), size=len(values))])
            for _ in range(config.eval.bootstrap_resamples)
        ]
        finite = np.asarray(estimates)[np.isfinite(estimates)]
        tail = (1 - config.eval.confidence_level) / 2
        point = kappa(values)
        results[key] = {
            "linear_weighted_kappa": point if np.isfinite(point) else "undefined",
            "ci": np.quantile(finite, [tail, 1 - tail]).tolist()
            if len(finite)
            else "undefined",
            "finite_bootstrap_draws": len(finite),
            "mean_by_rater": values.mean(axis=0).tolist(),
        }
    (folder / f"{name}_ratings.json").write_text(
        json.dumps(
            {
                "n_cases": len(merged),
                "case_source": name,
                "ratings": results,
                "git_commit": _git_commit(),
                "config": config.model_dump(mode="json"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--review-prefix",
        action="store_true",
        help="Score the prespecified prefix export.",
    )
    args = parser.parse_args()
    score(load_config(args.config), args.review_prefix)
