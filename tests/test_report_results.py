"""Regression checks for rerendering human-edited experiment reports."""

import json
from pathlib import Path

from src.config import load_config
from src.eval.report_results import render


def test_render_preserves_authored_text_and_skips_unfinished_arms(
    tmp_path: Path,
) -> None:
    """Repeated rendering replaces only the generated section when a result is complete."""
    cfg = load_config()
    cfg.paths.reports = tmp_path
    targets = [tmp_path / name for name in ("draft_report.md", "results.md")]
    for target in targets:
        target.write_text("Authored introduction.\n", encoding="utf8")
    (tmp_path / "e1.json").write_text('{"status":"in progress"}', encoding="utf8")
    render(cfg)
    assert all(
        p.read_text(encoding="utf8") == "Authored introduction.\n" for p in targets
    )
    fixture = {"status": "complete", "arms": {"full": {"exported": 1}}, "n": 1}
    (tmp_path / "e7.json").write_text(json.dumps(fixture), encoding="utf8")
    render(cfg)
    for target in targets:
        with target.open("a", encoding="utf8") as handle:
            handle.write("\nAuthored conclusion.\n")
    render(cfg)
    for target in targets:
        text = target.read_text(encoding="utf8")
        assert text.count("[E7 measurements]") == 1
        assert text.startswith("Authored introduction.")
        assert text.endswith("Authored conclusion.\n")
        assert "E1 measurements" not in text
