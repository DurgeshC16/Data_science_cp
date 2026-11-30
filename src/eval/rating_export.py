"""Build a blinded E7 export from real flow records and their retrieved evidence."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
import pandas as pd
from src.config import Config
from src.schema import OutputRecord


def export_cases(
    frame: pd.DataFrame,
    records: list[OutputRecord],
    details: dict[str, dict[str, Any]],
    features: list[str],
    directory: Path,
    cfg: Config,
) -> int:
    """Export up to 50 round-robin class-balanced cases, leaving rater decisions blank."""
    directory.mkdir(parents=True, exist_ok=True)
    by_id = {r.flow_id: r for r in records if r.tier_reached == 2}
    candidates = frame.loc[
        frame["flow_id"].isin(by_id), ["flow_id", "multiclass_label"]
    ].sample(frac=1, random_state=cfg.seed)
    candidates["rank"] = candidates.groupby("multiclass_label").cumcount()
    chosen = candidates.sort_values("rank", kind="stable").head(50)
    values = frame.set_index("flow_id")
    sheet = directory / "blinded_rating_sheet.csv"
    with sheet.open("w", newline="", encoding="utf8") as handle:
        out = csv.writer(handle)
        out.writerow(
            [
                "case",
                "flow_features_scaled",
                "shap",
                "retrieved_text",
                "classification",
                "explanation",
                "action",
                "correctness",
                "clarity",
                "usefulness",
            ]
        )
        for i, key in enumerate(chosen.flow_id, 1):
            detail = details[key]
            r = by_id[key]
            out.writerow(
                [
                    i,
                    json.dumps(values.loc[key, features].to_dict()),
                    json.dumps(detail["shap_features"]),
                    json.dumps(detail["passages"]),
                    r.final_classification,
                    r.explanation,
                    r.recommended_action,
                    "",
                    "",
                    "",
                ]
            )
    for who in ["a", "b"]:
        destination = directory / f"rater_{who}.csv"
        if not destination.exists():
            destination.write_bytes(sheet.read_bytes())
    return len(chosen)
