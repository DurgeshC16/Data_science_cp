"""Export independent rating sheets from a fixed prefix of genuine recorded flows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import Config, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.eval.rating_export import export_cases
from src.schema import OutputRecord
from src.tier1.train import _git_commit


def export(cfg: Config, recording: Path, prefix: int) -> None:
    """Verify alignment with the frozen sample and export up to 50 blinded cases."""
    reports = PROJECT_ROOT / cfg.paths.reports
    private = reports / "private_runs"
    frozen = pd.read_parquet(private / "e3/frozen_sample.parquet").head(prefix)
    if not 1 <= prefix <= len(frozen):
        raise ValueError("Prefix must be positive and within the frozen sample")
    with recording.open(encoding="utf8") as stream:
        rows = [
            OutputRecord.model_validate_json(line)
            for _, line in zip(range(prefix), stream)
        ]
    expected = frozen["flow_id"].astype(str).tolist()
    if [r.flow_id for r in rows] != expected:
        raise ValueError(
            "The recording is incomplete or its prefix differs from the frozen sample"
        )
    evidence = {}
    for row in rows:
        if row.tier_reached == 2:
            file = reports / "tier2_samples" / "test_sample" / f"{row.flow_id}.json"
            sample = json.loads(file.read_text(encoding="utf8"))
            evidence[row.flow_id] = sample["evidence"]
            if not evidence[row.flow_id]:
                raise ValueError("An escalated record is missing its original evidence")
    if len(evidence) < 50:
        raise ValueError(
            "The prespecified prefix has fewer than 50 genuine escalations"
        )
    columns = [
        c
        for c in frozen.columns
        if c not in {"flow_id", "binary_label", "multiclass_label"}
    ]
    destination = private / "e7_review"
    count = export_cases(frozen, rows, evidence, columns, destination, cfg)
    out = {
        "git_commit": _git_commit(),
        "config": cfg.model_dump(mode="json"),
        "study": "E7 prefix export for early independent review",
        "prefix_rows": prefix,
        "eligible_escalated": len(evidence),
        "exported": count,
        "selection": "First fixed prefix of the frozen shuffled sample, then seeded round-robin by true class.",
        "ratings": "not measured",
        "scope": "This sheet is separate from full-sample E7. Evidence and ratings stay local.",
    }
    (reports / "e7_review_export.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--prefix", type=int, required=True)
    args = parser.parse_args()
    export(load_config(args.config), args.recording, args.prefix)
