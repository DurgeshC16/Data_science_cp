"""Evaluate the complete zero-day CLI run from its original per-flow records."""

from __future__ import annotations
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Config, load_config
from src.schema import OutputRecord


def evaluate_saved(cfg: Config) -> None:
    """Validate the zero-day run against split identities and score its original verdicts."""
    reports = PROJECT_ROOT / cfg.paths.reports
    stats = json.loads((reports / "run_stats_zeroday.json").read_text(encoding="utf8"))
    if stats["backend"] != "ollama" or stats["dataset"] != cfg.data.dataset:
        raise ValueError("expected the real zero-day run for the configured dataset")
    labels = pd.read_parquet(
        PROJECT_ROOT / cfg.paths.processed / stats["input_name"],
        columns=["flow_id", "multiclass_label"],
    ).set_index("flow_id")
    rows = [
        OutputRecord.model_validate_json(line)
        for line in (reports / "private_runs/zeroday.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    if (
        len(rows) != len(labels)
        or len(rows) != stats["total_flows"]
        or {r.flow_id for r in rows} != set(labels.index)
    ):
        raise ValueError("incomplete zero-day record set")
    gate = json.loads((reports / "gate_report.json").read_text(encoding="utf8"))
    (run,) = [
        r
        for r in gate["runs"]
        if r["family"] == stats["model_family"]
        and r["task"] == stats["model_task"]
        and r["seed"] == cfg.tier1.seeds[0]
    ]
    rng = np.random.default_rng(cfg.seed)

    def rate(bits: list[bool]) -> dict:
        n = len(bits)
        if n == 0:
            return {"n": 0, "rate": "not measured", "ci": "not measured"}
        p = sum(bits) / n
        draws = rng.binomial(n, p, cfg.eval.bootstrap_resamples) / n
        tail = (1 - cfg.eval.confidence_level) / 2
        return {
            "n": n,
            "count": sum(bits),
            "rate": p,
            "ci": np.quantile(draws, [tail, 1 - tail]).tolist(),
        }

    escalated = [r for r in rows if r.tier_reached == 2]
    result = {
        "experiment": "e5",
        "status": "complete",
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "config": cfg.model_dump(mode="json"),
        "source_stats": "run_stats_zeroday.json",
        "n": len(rows),
        "zero_day_escalation": rate([r.tier_reached == 2 for r in rows]),
        "test_reference": run["test"]["profiles"]["p10"],
        "class_escalation": {
            c: rate(
                [
                    r.tier_reached == 2
                    for r in rows
                    if labels.at[r.flow_id, "multiclass_label"] == c
                ]
            )
            for c in sorted(set(labels.multiclass_label))
        },
        "among_escalated": {
            c: rate([r.final_classification == c for r in escalated])
            for c in ("Likely Benign", "Likely Malicious", "Needs Human Review")
        },
        "flagged_among_escalated": rate(
            [
                r.final_classification in {"Likely Malicious", "Needs Human Review"}
                for r in escalated
            ]
        ),
        "fallbacks": stats["fallbacks"],
        "limitation": "47 held-out flows in two attack families.",
    }
    (reports / "e5.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    evaluate_saved(load_config(parser.parse_args().config))
