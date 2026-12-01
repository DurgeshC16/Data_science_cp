"""Render the review handout and PPT update table from measured report JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.config import Config, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config


def render(cfg: Config) -> None:
    """Load aggregate experiment reports and write the current review handout."""
    directory = PROJECT_ROOT / cfg.paths.reports

    def load(name: str) -> dict[str, Any]:
        path = directory / f"{name}.json"
        return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}

    benchmark = load("tier1_benchmark")
    classes = load("tier1_class_results")
    choice = benchmark["chosen_default"]
    seed = classes["served_seed"]
    fit = next(
        r
        for r in benchmark["runs"]
        if r["seed"] == seed and all(r[k] == v for k, v in choice.items())
    )
    metrics = fit["test"]
    multiclass = {
        r["family"]: r for r in benchmark["aggregates"] if r["task"] == choice["task"]
    }
    rf = multiclass["random_forest"]["mean"]
    chosen_mean = multiclass[choice["family"]]["mean"]
    gain = 100 * (chosen_mean["test.accuracy"] - rf["test.accuracy"])
    capture = load("e3_error_capture")
    gate = next(
        r
        for r in load("gate_report")["runs"]
        if r["seed"] == seed and all(r[k] == v for k, v in choice.items())
    )
    profile = gate["test"]["profiles"]["p10"]
    rate = profile["escalation_rate"]
    g_lo, g_hi = profile["escalation_rate_ci"]
    cap_lo, cap_hi = capture["gate_minus_random_capture_ci"]
    tier2 = load("tier2_reliability_full") or load("tier2_reliability")
    source = (
        "tier2_reliability_full" if tier2["n_flows"] != 200 else "tier2_reliability"
    )
    b = tier2["pilot_detection"]["binary"]
    b_lo, b_hi = b["paired_cascade_minus_tier1_f1_ci"]
    r = load("retrieval_eval")["held_out"]
    z = load("e5")["zero_day_escalation"]
    lo, hi = classes["served_test_macro_f1_ci"]
    lines = [
        "# Cascade-XID course project review",
        "",
        "## Contributions and headline findings",
        "",
        "Cascade-XID combines a validation-selected multiclass XGBoost model, a calibrated confidence gate, predicted-class Tree SHAP, local retrieval and schema-checked Ollama explanations. The gate concentrates Tier-1 errors into a small set of flows. Classification quality, explanation validity, grounded evidence and resource use have separate measures.",
        "",
        f"On {metrics['n_samples']:,} test flows, the served seed achieved **{metrics['accuracy']:.2%} accuracy**, **{metrics['macro_precision']:.2%} macro precision**, **{metrics['macro_recall']:.2%} macro recall** and **{metrics['macro_f1']:.4f} macro-F1** (95% bootstrap CI {lo:.4f} to {hi:.4f}). [Benchmark](tier1_benchmark.json) and [class intervals](tier1_class_results.json).",
        "",
        f"The calibrated p10 gate escalated **{rate:.2%}** (95% CI {g_lo:.2%} to {g_hi:.2%}). It captured **{capture['gate_captured']}/{capture['errors']}** Tier-1 errors versus **{capture['random_captured']}/{capture['errors']}** with seeded random routing at {capture['escalations_per_policy']:,} routes each. Paired error-capture gain 95% CI {100*cap_lo:.2f} to {100*cap_hi:.2f} percentage points. [Routing comparison](e3_error_capture.json) and [gate profiles](gate_report.json).",
        "",
        f"The real-model run on **{tier2['n_flows']:,}** flows recorded **{tier2['fallback']['count']}/{tier2['n_escalated']}** fallbacks, **{tier2['n_attempts']}** attempts, {tier2['prompt_tokens']:,} input tokens and {tier2['output_tokens']:,} output tokens. Counting review as an alert, binary macro-F1 was {b['tier1_macro_f1']:.4f} for Tier 1 and {b['cascade_macro_f1']:.4f} with overrides (paired change 95% CI {b_lo:+.4f} to {b_hi:+.4f}). [Real-generation audit]({source}.json).",
        "",
        "## Benchmark comparison",
        "",
        "| Task | Model | Accuracy | Macro P | Macro R | Macro-F1 mean ± SD | Validation-row p95 latency |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if "error_changes" in b:
        changes = b["error_changes"]
        lines.insert(
            lines.index("## Benchmark comparison"),
            f"The override policy corrected {changes['errors_corrected']} Tier-1 binary errors and introduced {changes['errors_introduced']} on that run. [Real-generation audit]({source}.json).\n",
        )
    names = {"random_forest": "Random Forest", "mlp": "MLP", "xgboost": "XGBoost"}
    for row in benchmark["aggregates"]:
        m, sd = row["mean"], row["std"]
        lines.append(
            f"| {row['task']} | {names[row['family']]} | {m['test.accuracy']:.2%} | {m['test.macro_precision']:.2%} | {m['test.macro_recall']:.2%} | {m['test.macro_f1']:.4f} ± {sd['test.macro_f1']:.4f} | {m['latency.p95_ms']:.3f} ms |"
        )
    lines.extend(
        [
            "",
            "[Three-seed model measurements](tier1_benchmark.json).",
            "",
            "![Served multiclass confusion matrix](figures/tier1_confusion_multiclass_xgboost.png)",
            "",
            "## Supporting experiments",
            "",
            f"- **Retrieval.** Held-out Recall@3 was {r['recall_at_3']:.2%} on {r['n_queries']} unreviewed queries (95% CI {r['recall_at_3_ci'][0]:.2%} to {r['recall_at_3_ci'][1]:.2%}). [Retrieval](retrieval_eval.json).",
            f"- **Unseen attack classes.** {z['count']}/{z['n']} escalated (95% CI {z['ci'][0]:.2%} to {z['ci'][1]:.2%}). All escalations reached human review. [Zero-day study](e5.json).",
            "- **Ablations.** Per-class recall, the destination-port shortcut check and nine gate/calibration variants are available. [Class metrics](tier1_class_results.json), [port](port_ablation.json) and [gate ablations](e3_gate_ablations.json).",
            "- **Validator.** On the pilot, first-response binary macro-F1 was 0.9581. The validated policy scored 0.9350, with three additional benign alerts and no change in attacks flagged. [Validator replay](e4_validator_pilot.json).",
        ]
    )
    prompt = load("prompt_comparison")
    for name, row in prompt.get("splits", {}).items():
        v1, v2 = (row["arms"][k] for k in ("original", "compact"))
        lo, hi = row["compact_minus_original_acceptance_ci"]
        lines.append(
            f"- **Compact prompt on {name}.** Acceptance {round(v1['accepted']['rate'] * row['n'])}/{row['n']} → {round(v2['accepted']['rate'] * row['n'])}/{row['n']} (paired 95% CI for the change {lo:+.1%} to {hi:+.1%}). Input tokens {v1['prompt_tokens']:,} → {v2['prompt_tokens']:,}. These are non-test results. [Prompt comparison](prompt_comparison.json)."
        )
    if prompt.get("splits"):
        lines.extend(
            [
                "",
                "![Acceptance by prompt and non-test split](figures/tier2_prompt_acceptance.png)",
                "",
            ]
        )
    for name, purpose in (
        ("e1", "Full-sample detection"),
        ("e2", "Gate-profile cost and latency"),
        ("e3", "Generated routing comparison"),
        ("e4", "SHAP and retrieval ablations"),
        ("e7", "Blinded case export"),
    ):
        report = load(name)
        status = (
            f"completed on {report['n']:,} flows. [{name.upper()}]({name}.json)."
            if report.get("status") == "complete"
            else "not measured in a completed run."
        )
        if name == "e7" and report.get("status") != "complete":
            early = load("e7_review_export")
            if early:
                status = f"{early['exported']} cases from a fixed prefix of {early['prefix_rows']:,} flows. Ratings are not measured. [Review export](e7_review_export.json)."
        lines.append(f"- **{purpose}.** {status}")
    lines.extend(
        [
            "",
            "![Equal-count routing control](figures/e3_error_capture.png)",
            "",
            "## PPT update guide",
            "",
            "| Previous slide value | Replacement | Scope |",
            "| --- | --- | --- |",
            f"| Accuracy 86.2% | **{metrics['accuracy']:.2%}** | Served multiclass Tier 1, full test split |",
            f"| Macro-F1 0.834 | **{metrics['macro_f1']:.4f}** | Same fit and split |",
            f"| Escalation 11.7% | **{rate:.2%}** | Calibrated p10 gate, full test split |",
            f"| RF improvement 2.9 pp | **{gain:+.2f} pp accuracy** and **{chosen_mean['test.macro_f1'] - rf['test.macro_f1']:+.4f} macro-F1** | Three-seed mean XGBoost minus Random Forest, multiclass |",
            f"| About 88% fewer LLM invocations | **{1-rate:.2%} of flows avoid Tier-2 routing** | Full-test gate versus routing every flow. Real attempts include retries and require their own denominator. |",
            "",
            "Use the held-out above for Tier 1 and the routing table for the central gate claim. Put real-model fallback and binary quality on a separate slide with the sample size. The benchmark used validation for selection. The final test set was reserved for reporting.",
            "",
            "## Limitations and next measurements",
            "",
            "Cascade-XID is a research prototype. CICIDS2017 labels and destination-port shortcuts can limit generalization. The unseen-class holdout has 47 flows. The validation prompt study has small routed samples. Retrieval and ATT&CK mapping require independent review. Human explanation quality and monetary cost are unmeasured. Cross-dataset testing and an independent reproduction of end-to-end training remain future work.",
            "",
            "[Objective scorecard](../docs/16_research_objectives.md) · [Detailed experiments](results.md) · [Demonstration guide](../docs/17_review_guide.md)",
        ]
    )
    (directory / "review_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    render(load_config(parser.parse_args().config))
