"""Smoke test for a clean dashboard without recorded per-flow artifacts."""

from pathlib import Path

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT, load_config


def test_demo_renders_without_flow_files_or_model_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Show which reports are missing and keep the recorded workspace navigable."""
    cfg = load_config().model_dump(mode="json")
    cfg["paths"]["reports"] = str(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf8")
    monkeypatch.setenv("CASCADE_XID_CONFIG", str(config_path))
    app = AppTest.from_file(str(PROJECT_ROOT / "app" / "demo.py")).run(timeout=30)
    assert not app.exception
    assert app.title[0].value == "Detection overview"
    assert any(
        "Tier-1 benchmark report unavailable" in element.value
        for element in app.warning
    )
    app.sidebar.radio[0].set_value("Traffic Analysis").run()
    assert not app.exception
    assert any(
        "Per-flow replay requires a genuine local recording" in element.value
        for element in app.info
    )
