"""Promote measured Tier-1 selections and gate thresholds into the configured YAML."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.tier1.train import _git_commit


def promote(config_path: Path, stage: str) -> None:
    """Apply the requested measured model or gate settings and write their provenance."""
    cfg = load_config(config_path)
    reports = PROJECT_ROOT / cfg.paths.reports
    benchmark_path = reports / "tier1_benchmark.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf8"))
    choice = benchmark["chosen_default"]
    if benchmark["dataset"] != cfg.data.dataset or choice["task"] != "multiclass":
        raise ValueError("served model requires a matching multiclass benchmark")
    sources = [benchmark_path]
    values = {"model": choice["family"]}
    section = "tier1"
    if stage == "gate":
        path = reports / "gate_report.json"
        gate = json.loads(path.read_text(encoding="utf8"))
        if gate["dataset"] != benchmark["dataset"] or gate["threshold_fit_split"] != cfg.gate.threshold_fit_split:
            raise ValueError("gate report does not match this dataset and threshold split")
        record, = [r for r in gate["runs"] if r["task"] == choice["task"]
                   and r["family"] == choice["family"] and r["seed"] == cfg.tier1.seeds[0]]
        values = {k: record["thresholds"][k] for k in ("max_prob_threshold", "entropy_threshold")}
        sources.append(path)
        section = "gate"
    content = config_path.read_text(encoding="utf8")
    for key, value in values.items():
        pattern = rf"(?ms)(^{section}:\n(?:(?!^\S).)*?^  {key}: )[^\n]*"
        content, count = re.subn(pattern, lambda m: m[1] + str(value), content, count=1)
        if count != 1:
            raise ValueError(f"missing {section}.{key}")
    temporary = config_path.with_suffix(".tmp")
    temporary.write_text(content, encoding="utf8")
    load_config(temporary)
    evidence = {
        "git_commit": _git_commit(), "dataset": cfg.data.dataset, "task": choice["task"],
        "seed": cfg.tier1.seeds[0], "values": values,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "config_sha256": hashlib.sha256(temporary.read_bytes()).hexdigest(),
    }
    if stage == "gate":
        evidence["tie_cutoff"] = record["thresholds"]["tie_cutoff"]
    (reports / f"{stage}_selection.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf8")
    temporary.replace(config_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("model", "gate"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    promote(args.config, args.stage)
