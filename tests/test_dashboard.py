"""Dashboard integration checks using published metrics and isolated local fixtures."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.data import (
    FlowRun,
    curate_recordings,
    decode_records,
    export_records,
    read_report,
    read_upload,
    selected_run,
)
from app.replay import decode_replay, encode_replay
from src.config import PROJECT_ROOT, load_config


def test_overview_matches_benchmark_and_routes_to_research() -> None:
    """Render published scorecards using the served model's recorded fit."""
    app = AppTest.from_file(str(PROJECT_ROOT / "app/demo.py"), default_timeout=20).run()
    reports = PROJECT_ROOT / load_config().paths.reports
    fit = selected_run(
        read_report(reports / "tier1_benchmark.json"),
        read_report(reports / "tier1_class_results.json"),
    )
    assert not app.exception
    cards = {m.label: m.value for m in app.metric}
    assert cards["Tier-1 macro-F1"] == f"{fit['test']['macro_f1']:.2%}"
    assert cards["Test flows"] == f"{fit['test']['n_samples']:,}"
    app.sidebar.radio[0].set_value("Research Analytics").run()
    assert app.title[0].value == "Research Analytics"
    assert not app.exception
    assert any(item.value == "Confusion matrix" for item in app.subheader)
    app.sidebar.radio[0].set_value("System Architecture").run()
    assert any(item.label == "Inspect a stage" for item in app.radio)
    assert not app.exception


def test_upload_respects_cap_and_rejects_id_collisions() -> None:
    """CSV rows remain bounded and every result can be addressed unambiguously."""
    frame, limited = read_upload(
        io.BytesIO(b"Flow Duration,destination_port\n18,123\n19,456\n"), 1
    )
    assert frame["flow_id"].tolist() == ["upload-0001"]
    assert limited
    with pytest.raises(ValueError, match="unique"):
        read_upload(io.BytesIO(b"flow_id,destination_port\nsame,123\nsame,456\n"), 2)


def test_recorded_mode_validates_and_exports_without_an_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A local saved record is portable, and its CSV cannot trigger a spreadsheet formula."""
    config = load_config().model_dump(mode="json")
    config["paths"]["reports"] = tmp_path.as_posix()
    import yaml

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf8")
    monkeypatch.setenv("CASCADE_XID_CONFIG", str(path))
    record = {
        "flow_id": "test-record",
        "final_classification": "Normal",
        "explanation": "=1+1",
        "attack_technique": None,
        "confidence": 0.98,
        "recommended_action": "Review as needed.",
        "evidence_used": [],
        "tier_reached": 1,
        "llm_invoked": False,
    }
    json_data, csv_data = export_records([record])
    assert "'=1+1" in csv_data
    import json

    directory = tmp_path / "private_runs"
    directory.mkdir()
    (directory / "real200.jsonl").write_text(
        json.dumps(json.loads(json_data)[0]), encoding="utf8"
    )
    app = AppTest.from_file(str(PROJECT_ROOT / "app/demo.py"), default_timeout=20).run()
    app.sidebar.radio[0].set_value("Traffic Analysis").run()
    assert not app.exception
    assert app.selectbox[0].value == "Curated walkthrough"
    assert {m.label: m.value for m in app.metric}["Scored flows"] == "1"
    next(b for b in app.button if b.label == "Investigate selected flow").click().run()
    assert app.title[0].value == "Threat Investigation"
    assert not app.exception
    app.sidebar.radio[0].set_value("Export").run()
    initial_downloads = [button.proto.id for button in app.get("download_button")]
    assert len(initial_downloads) == 3
    (directory / "zeroday.jsonl").write_text(
        json.dumps({**record, "flow_id": "other-record"}), encoding="utf8"
    )
    app.sidebar.radio[0].set_value("Traffic Analysis").run()
    app.selectbox[0].set_value("47-flow unseen-class holdout").run()
    assert not app.exception
    next(b for b in app.button if b.label == "Export this run").click().run()
    assert app.title[0].value == "Export"
    assert all(
        button.proto.id not in initial_downloads
        for button in app.get("download_button")
    )
    app.sidebar.radio[0].set_value("Traffic Analysis").run()
    next(x for x in app.radio if x.label == "Demonstration mode").set_value(
        "Live inference"
    ).run()
    assert not app.exception
    assert next(b for b in app.button if b.label == "Analyze flows")


def test_upload_uses_cicids2017_header_deduplication() -> None:
    """Accept the documented CICFlowMeter duplicate through the real CSV path."""
    csv = io.BytesIO(
        b" Fwd Header Length,Flow Duration, Fwd Header Length\n10,200,10\n"
    )
    frame, _ = read_upload(csv, 5, "cicids2017")
    assert frame.columns.tolist() == ["flow_id", "fwd_header_length", "flow_duration"]
    assert frame["fwd_header_length"].tolist() == [10]


def test_curated_walkthrough_preserves_genuine_record_shapes() -> None:
    """Illustrative selection keeps outputs unchanged and tracks source separately."""
    fixture = {
        "explanation": "Evidence for testing.",
        "attack_technique": None,
        "confidence": 0.75,
        "recommended_action": "Review evidence.",
        "evidence_used": [],
        "llm_invoked": False,
    }
    frozen_records = [
        {
            **fixture,
            "flow_id": key,
            "tier_reached": tier,
            "final_classification": verdict,
        }
        for key, tier, verdict in [
            ("benign", 1, "Normal"),
            ("attack", 1, "DoS"),
            ("uncertain", 2, "Likely Benign"),
            ("fallback", 2, "Needs Human Review"),
        ]
    ]
    accepted_record = {
        **fixture,
        "flow_id": "accepted",
        "tier_reached": 2,
        "final_classification": "Likely Malicious",
    }
    frozen = FlowRun(
        "Frozen test", frozen_records, {"uncertain": {"shap_features": [{}]}}, {}, {}
    )
    validation = FlowRun(
        "Validation",
        [accepted_record],
        {"accepted": {"tier2_output": {"fallback_used": False}}},
        {},
        {},
    )
    run = curate_recordings(frozen, validation)
    assert [r["flow_id"] for r in run.records] == [
        "benign",
        "attack",
        "uncertain",
        "accepted",
        "fallback",
    ]
    assert run.cases["accepted"] == ("Accepted Tier-2 explanation", "Validation")
    assert decode_records(export_records(run.records)[0]) == run.records


def test_replay_roundtrip_preserves_evidence_and_rejects_invalid_packages() -> None:
    """Replay preserves analyst evidence, preserves outputs and validates imported rows."""
    import json

    record = {
        "flow_id": "replay-check",
        "final_classification": "Needs Human Review",
        "explanation": "Evidence retained for review.",
        "attack_technique": None,
        "confidence": 0.75,
        "recommended_action": "Review evidence.",
        "evidence_used": ["passage"],
        "tier_reached": 2,
        "llm_invoked": True,
    }
    details = {
        "replay-check": {
            "tier1_verdict": "Normal",
            "entropy": 0.25,
            "shap_features": [{"feature": "flow_duration", "shap_value": -0.25}],
            "passages": [
                {"text": "Sample evidence.", "metadata": {"name": "Test reference"}}
            ],
            "raw_outputs": ["private backend trace"],
            "tier2_output": {"fallback_used": True},
        }
    }
    run = FlowRun(
        "Run",
        [record],
        details,
        {"unverified": "metrics"},
        {"replay-check": ("Fallback", "Test")},
    )
    payload = encode_replay(run, run.records)
    replay = decode_replay(payload)
    assert replay.records == run.records and replay.cases == run.cases
    assert replay.details["replay-check"]["entropy"] == 0.25
    assert (
        replay.details["replay-check"]["passages"][0]["metadata"]["name"]
        == "Test reference"
    )
    assert "private backend trace" not in payload and replay.stats == {}
    parsed = json.loads(payload)
    parsed["cases"][0]["evidence"]["shap_features"][0]["shap_value"] = "invalid"
    with pytest.raises(ValueError):
        decode_replay(json.dumps(parsed))
