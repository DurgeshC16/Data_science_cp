"""Dashboard integration checks using published metrics and isolated local fixtures."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.data import export_records, read_report, read_upload, selected_run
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
    app.sidebar.radio[0].set_value("Research evidence").run()
    assert app.title[0].value == "Research evidence"
    assert not app.exception
    app.sidebar.radio[0].set_value("Benchmark").run()
    assert not app.exception
    assert app.title[0].value == "Model benchmark"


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
    app.sidebar.radio[0].set_value("Flow analysis").run()
    assert not app.exception
    assert app.selectbox[0].value == "200-flow real-model pilot"
    assert {m.label: m.value for m in app.metric}["Scored flows"] == "1"
    initial_downloads = [button.proto.id for button in app.get("download_button")]
    (directory / "zeroday.jsonl").write_text(
        json.dumps({**record, "flow_id": "other-record"}), encoding="utf8"
    )
    app.run()
    app.selectbox[0].set_value("47-flow unseen-class holdout").run()
    assert not app.exception
    assert len(initial_downloads) == 2
    assert all(
        button.proto.id not in initial_downloads
        for button in app.get("download_button")
    )
    next(x for x in app.radio if x.label == "Demonstration mode").set_value(
        "Live inference"
    ).run()
    assert not app.exception
    assert app.button[0].label == "Analyze flows"


def test_upload_uses_cicids2017_header_deduplication() -> None:
    """Accept the documented CICFlowMeter duplicate through the real CSV path."""
    csv = io.BytesIO(
        b" Fwd Header Length,Flow Duration, Fwd Header Length\n10,200,10\n"
    )
    frame, _ = read_upload(csv, 5, "cicids2017")
    assert frame.columns.tolist() == ["flow_id", "fwd_header_length", "flow_duration"]
    assert frame["fwd_header_length"].tolist() == [10]
