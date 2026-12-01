"""Validated report inputs, CSV uploads and exports for the Cascade-XID dashboard."""

from __future__ import annotations

import csv
import io
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

from src.schema import OutputRecord


def read_report(path: Path) -> dict[str, Any]:
    """Read an optional aggregate report, returning an empty mapping when unavailable."""
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return result if isinstance(result, dict) else {}


def selected_run(benchmark: dict, classes: dict, task: str | None = None) -> dict:
    """Resolve the reported served fit by explicit task, family and seed."""
    choice = benchmark.get("chosen_default", {})
    return next(
        (
            row
            for row in benchmark.get("runs", [])
            if row["task"] == (task or choice.get("task"))
            and row["family"] == choice.get("family")
            and row["seed"] == classes.get("served_seed")
        ),
        {},
    )


def read_upload(
    source: BinaryIO, limit: int, dataset: str | None = None
) -> tuple[pd.DataFrame, bool]:
    """Read a bounded CSV with unique columns and unique, nonempty flow IDs."""
    from src.data.loader import _fix_cicids2017_columns, normalise_columns

    source.seek(0)
    header = next(csv.reader(io.StringIO(source.readline().decode("utf-8-sig"))), [])
    if not header or not all(column.strip() for column in header):
        raise ValueError("Use a CSV with a header and nonempty column names.")
    names = normalise_columns(pd.DataFrame(columns=header)).columns
    duplicates = {name: count for name, count in Counter(names).items() if count > 1}
    if duplicates:
        if dataset != "cicids2017" or duplicates != {"fwd_header_length": 2}:
            raise ValueError("Column names must be unique after normalization.")
        names = list(names)
        first = names.index("fwd_header_length")
        names[names.index("fwd_header_length", first + 1)] = "fwd_header_length.1"
        if len(names) != len(set(names)):
            raise ValueError("Ambiguous CICIDS2017 Fwd Header Length columns.")
    source.seek(0)
    frame = pd.read_csv(
        source,
        header=0,
        names=list(names),
        nrows=limit + 1,
        dtype={"flow_id": "string"},
    )
    if dataset == "cicids2017":
        frame = _fix_cicids2017_columns(frame)
    if frame.empty:
        raise ValueError("Provide at least one flow row.")
    truncated = len(frame) > limit
    frame = frame.iloc[:limit].copy()
    if "flow_id" not in frame:
        frame.insert(0, "flow_id", [f"upload-{i+1:04d}" for i in range(len(frame))])
    ids = frame["flow_id"].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Flow identifiers must be populated and unique.")
    frame["flow_id"] = ids
    return frame, truncated


@dataclass(frozen=True)
class FlowRun:
    """A labeled analysis run with schema-checked records and optional evidence."""

    label: str
    records: list[dict]
    details: dict
    stats: dict
    cases: dict[str, tuple[str, str]]


def decode_records(payload: str) -> list[dict]:
    """Validate an exported JSON array or a newline-delimited record file."""
    if payload.lstrip().startswith("["):
        records = [
            OutputRecord.model_validate(item).model_dump(mode="json")
            for item in json.loads(payload)
        ]
    else:
        records = [
            OutputRecord.model_validate_json(line).model_dump(mode="json")
            for line in payload.splitlines()
            if line.strip()
        ]
    if not records or len({r["flow_id"] for r in records}) != len(records):
        raise ValueError("The recording is empty or has duplicate records.")
    return records


def read_recording(path: Path, sample_dir: Path) -> tuple[list[dict], dict]:
    """Load schema-checked recorded outputs and optional original Tier-2 evidence."""
    records = decode_records(path.read_text(encoding="utf-8"))
    details = {}
    for record in records:
        key = record["flow_id"]
        if record["tier_reached"] != 2 or Path(key).name != key:
            continue
        sample = read_report(sample_dir / f"{key}.json")
        parsed = sample.get("parsed_output") or {}
        if sample:
            details[key] = {
                **(sample.get("evidence") or {}),
                "tier2_output": parsed,
                "tier1_verdict": parsed.get("tier1_verdict"),
                "attempts": sample.get("attempts"),
                "cached": sample.get("cache_hit"),
                "elapsed_ms": sum(
                    item.get("latency_ms") or 0
                    for item in sample.get("call_metrics", [])
                ),
            }
    return records, details


def curate_recordings(frozen: FlowRun, validation: FlowRun) -> FlowRun:
    """Choose distinct illustrative cases from existing outputs without changing them."""

    def accepted(run: FlowRun, record: dict) -> bool:
        answer = run.details.get(record["flow_id"], {}).get("tier2_output", {})
        return bool(answer and not answer.get("fallback_used"))

    def fallback(run: FlowRun, record: dict) -> bool:
        answer = run.details.get(record["flow_id"], {}).get("tier2_output", {})
        return bool(
            answer.get("fallback_used")
            or record["final_classification"] == "Needs Human Review"
        )

    specs = [
        (
            "Normal traffic",
            frozen,
            lambda r: r["tier_reached"] == 1 and r["final_classification"] == "Normal",
        ),
        (
            "Detected attack",
            frozen,
            lambda r: r["tier_reached"] == 1 and r["final_classification"] != "Normal",
        ),
        (
            "Uncertain flow",
            frozen,
            lambda r: r["tier_reached"] == 2
            and bool(frozen.details.get(r["flow_id"], {}).get("shap_features")),
        ),
        ("Accepted Tier-2 explanation", validation, lambda r: accepted(validation, r)),
        ("Human-review fallback", frozen, lambda r: fallback(frozen, r)),
    ]
    records: list[dict] = []
    details = {}
    cases: dict[str, tuple[str, str]] = {}
    for name, run, criterion in specs:
        candidates = (
            sorted(run.records, key=lambda row: row["confidence"])
            if name == "Uncertain flow"
            else run.records
        )
        if name == "Accepted Tier-2 explanation":
            candidates = sorted(
                candidates, key=lambda row: row["attack_technique"] is None
            )
        for record in candidates:
            key = record["flow_id"]
            if key not in cases and criterion(record):
                records.append(record)
                details[key] = run.details.get(key, {})
                cases[key] = (name, run.label)
                break
    return FlowRun("Curated walkthrough", records, details, {}, cases)


def export_records(records: list[dict]) -> tuple[str, str]:
    """Serialize validated records to JSON and spreadsheet-safe CSV."""
    validated = [
        OutputRecord.model_validate(r).model_dump(mode="json") for r in records
    ]
    csv_rows = []
    for item in validated:
        row = {
            **item,
            "evidence_used": json.dumps(item["evidence_used"], ensure_ascii=False),
        }
        for key, value in row.items():
            if isinstance(value, str) and value.lstrip().startswith(
                ("=", "+", "-", "@")
            ):
                row[key] = "'" + value
        csv_rows.append(row)
    return (
        json.dumps(validated, ensure_ascii=False, indent=2),
        pd.DataFrame(csv_rows).to_csv(index=False, lineterminator="\n"),
    )
