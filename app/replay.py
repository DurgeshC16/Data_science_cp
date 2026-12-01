"""Portable replay of validated analyst records and their presentation evidence."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, FiniteFloat, model_validator

from app.data import FlowRun, decode_records
from src.schema import OutputRecord

VERSION = "cascade-xid/replay-v1"


class Attribution(BaseModel):
    """A saved signed attribution on the Tier-1 model scale."""

    feature: str
    shap_value: FiniteFloat
    direction: str | None = None


class ReferenceMetadata(BaseModel):
    """Displayable titles and identifiers from saved retrieval metadata."""

    document_id: str | None = None
    name: str | None = None


class Reference(BaseModel):
    """A recorded retrieved passage with source identifiers."""

    text: str
    technique_id: str | None = None
    cve_id: str | None = None
    document_id: str | None = None
    source_url: str | None = None
    score: FiniteFloat | None = None
    metadata: ReferenceMetadata | None = None


class TechniqueName(BaseModel):
    """Display name already captured in the validated Tier-2 output."""

    name: str


class Verdict(BaseModel):
    """Displayable fields from the original Tier-2 validation result."""

    classification: str | None = None
    attack_technique: TechniqueName | None = None
    fallback_used: bool | None = None


class Evidence(BaseModel):
    """Per-flow diagnostics included in a replay package."""

    tier1_verdict: str | None = None
    entropy: FiniteFloat | None = Field(default=None, ge=0)
    attempts: int | None = Field(default=None, ge=0)
    elapsed_ms: FiniteFloat | None = Field(default=None, ge=0)
    fallback_used: bool | None = None
    tier2_output: Verdict | None = None
    retrieval_query: str | None = None
    shap_features: list[Attribution] = Field(default_factory=list)
    passages: list[Reference] = Field(default_factory=list)


class Case(BaseModel):
    """An original analyst record and its optional investigation context."""

    record: OutputRecord
    evidence: Evidence
    title: str | None = None
    source: str | None = None


class ReplayPackage(BaseModel):
    """Versioned package with unique analyst records in display order."""

    format: Literal["cascade-xid/replay-v1"]
    label: str
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_flow_ids(self) -> ReplayPackage:
        """Keep flow selection and evidence aligned after import."""
        if len({case.record.flow_id for case in self.cases}) != len(self.cases):
            raise ValueError("Replay package flow IDs must be unique.")
        return self


def encode_replay(run: FlowRun, records: list[dict]) -> str:
    """Package the selected original records and displayable saved evidence."""
    cases = []
    for record in records:
        key = record["flow_id"]
        title, source = run.cases.get(key, (None, None))
        cases.append(
            Case(
                record=OutputRecord.model_validate(record),
                evidence=Evidence.model_validate(run.details.get(key, {})),
                title=title,
                source=source,
            )
        )
    return ReplayPackage(format=VERSION, label=run.label, cases=cases).model_dump_json(
        indent=2, exclude_none=True
    )


def decode_replay(payload: str) -> FlowRun:
    """Import a replay package or a plain JSON/JSONL analyst-record export."""
    if payload.lstrip().startswith("{"):
        try:
            candidate = json.loads(payload)
        except json.JSONDecodeError:
            candidate = {}
        if isinstance(candidate, dict) and "format" in candidate:
            package = ReplayPackage.model_validate(candidate)
            rows, details, cases = [], {}, {}
            for case in package.cases:
                key = case.record.flow_id
                rows.append(case.record.model_dump(mode="json"))
                details[key] = case.evidence.model_dump(mode="json", exclude_none=True)
                if case.title and case.source:
                    cases[key] = (case.title, case.source)
            return FlowRun(
                f"Imported replay | {package.label}", rows, details, {}, cases
            )
    return FlowRun("Imported saved records", decode_records(payload), {}, {}, {})
