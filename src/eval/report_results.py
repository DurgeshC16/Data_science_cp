"""Render completed frozen-sample experiments from their aggregate JSON reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import Config, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config


def render(cfg: Config) -> None:
    """Update the frozen-sample results in the detailed report and the report draft."""
    directory = PROJECT_ROOT / cfg.paths.reports
    sections: list[str] = []
    for name in ("e1", "e2", "e3", "e4", "e7"):
        path = directory / f"{name}.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text(encoding="utf8"))
        if report.get("status") != "complete":
            continue
        arms = report["arms"]
        n = report["n"]
        link = f"[{name.upper()} measurements]({path.name})"
        if name == "e7":
            sections.append(
                f"The blinded export contains {arms['full']['exported']} escalated cases. Human ratings are recorded separately. {link}"
            )
            continue
        lines = [f"### {name.upper()} on {n:,} test flows", ""]
        if name == "e2":
            execution = report.get("execution_llm_config", {})
            if execution.get("max_retries") == 0:
                lines.extend(
                    ["Every profile used one generation attempt per escalation.", ""]
                )
            lines.extend(
                [
                    "| Gate | Escalated | Input + output tokens per 1,000 flows | Mean / p95 batch response time (s) | Cache hits |",
                    "| --- | ---: | ---: | ---: | ---: |",
                ]
            )
            for arm, values in arms.items():
                latency = values["batch_response_latency_ms"]
                lines.append(
                    f"| {arm} | {values['escalation']['rate']:.2%} | {values['per_1000_original_tokens']:,.0f} | {latency['mean']/1000:.2f} / {latency['p95']/1000:.2f} | {values['cache_hits']} |"
                )
            lines.extend(
                [
                    "",
                    "Timing includes cache hits. Token counts include the original calls for replayed answers. Monetary cost is not measured.",
                ]
            )
            for arm, values in arms.items():
                replay = values.get("uncached_batch_response_replay_ms")
                if replay:
                    lines.append(
                        f"{arm} serial replay estimate, mean / p95 batch latency {replay['mean']/1000:.2f} / {replay['p95']/1000:.2f} s. This adds recorded backend call time for cache hits."
                    )
        else:
            lines.extend(
                [
                    "| Arm | Routed | Binary macro-F1 | 95% CI for difference from Tier 1 | Exact multiclass accuracy |",
                    "| --- | ---: | ---: | ---: | ---: |",
                ]
            )
            for arm, values in arms.items():
                lo, hi = values["binary_f1_difference_vs_tier1_ci"]
                lines.append(
                    f"| {arm} | {values['escalation']['rate']:.2%} | {values['binary']['macro_f1']:.4f} | {lo:+.4f} to {hi:+.4f} | {values['multiclass_exact_accuracy']['rate']:.2%} |"
                )
            if all("binary_error_changes" in values for values in arms.values()):
                lines.extend(
                    [
                        "",
                        "| Arm | Tier-1 errors corrected | Errors introduced |",
                        "| --- | ---: | ---: |",
                    ]
                )
                for arm, values in arms.items():
                    changes = values["binary_error_changes"]
                    lines.append(
                        f"| {arm} | {changes['errors_corrected']} | {changes['errors_introduced']} |"
                    )
        if name == "e3":
            lo, hi = report["paired_gate_minus_random_binary_macro_f1_ci"]
            lines.extend(
                [
                    "",
                    f"The paired 95% interval for gated minus random binary macro-F1 at equal escalation count was {lo:+.4f} to {hi:+.4f}.",
                ]
            )
            budget = report.get("equal_token_cost_sensitivity", {})
            if budget.get("status") == "measured":
                g, r = budget["arms"]["gate"], budget["arms"]["random"]
                lo, hi = budget["paired_gate_minus_random_macro_f1_ci"]
                lines.append(
                    f"After matching first-attempt count ({g['escalations']} per policy), input tokens ({g['input_tokens']:,}) and output tokens ({g['output_tokens']:,}), macro-F1 was {g['binary']['macro_f1']:.4f} for gating and {r['binary']['macro_f1']:.4f} for random routing (paired difference 95% CI {lo:+.4f} to {hi:+.4f}). This secondary comparison conditions on observed token lengths."
                )
            else:
                lines.append(
                    f"Exact token-matched quality is not measured. {budget.get('reason', 'Complete first-call telemetry was unavailable.')}"
                )
        lines.extend(["", link])
        sections.append("\n".join(lines))
    if not sections:
        return
    start = "<!-- frozen experiment measurements start -->"
    end = "<!-- frozen experiment measurements end -->"
    section = (
        start
        + "\n## Frozen-sample experiment measurements\n\n"
        + "\n\n".join(sections)
        + "\n"
        + end
    )
    for filename in ("results.md", "draft_report.md"):
        target = directory / filename
        original = target.read_text(encoding="utf8")
        if start in original:
            prefix, _, remainder = original.partition(start)
            _, separator, suffix = remainder.partition(end)
            if not separator:
                raise ValueError(f"Incomplete generated section in {filename}")
            updated = prefix + section + suffix
        else:
            updated = original.rstrip() + "\n\n" + section + "\n"
        target.write_text(updated, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    render(load_config(parser.parse_args().config))
