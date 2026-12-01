"""Render the submission tables and slide-ready figures from measured artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Config, load_config  # noqa: E402


def _confusion(figures: Path, benchmark: dict, seed: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    for axis, family, name in zip(
        axes, ("random_forest", "xgboost"), ("Random Forest", "XGBoost")
    ):
        row = next(
            run
            for run in benchmark["runs"]
            if (run["task"], run["family"], run["seed"]) == ("multiclass", family, seed)
        )
        matrix = row["test"]["confusion_matrix"]
        labels, counts = matrix["labels"], matrix["matrix"]
        fractions = [
            [n / sum(values) if sum(values) else 0 for n in values] for values in counts
        ]
        picture = axis.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
        axis.set_title(name, fontweight="bold")
        axis.set_xticks(range(len(labels)), labels, rotation=38, ha="right")
        axis.set_yticks(range(len(labels)), labels)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        for i, values in enumerate(counts):
            for j, value in enumerate(values):
                axis.text(
                    j,
                    i,
                    f"{value:,}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if fractions[i][j] > 0.55 else "#112338",
                )
    fig.colorbar(picture, ax=axes, shrink=0.72, label="Fraction of true class")
    fig.suptitle(
        f"CICIDS2017 multiclass test confusion matrices | seed {seed}",
        fontweight="bold",
    )
    fig.savefig(figures / "submission_confusion.png", dpi=175)
    plt.close(fig)


def _research(figures: Path, routing: dict, reliability: dict) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4), layout="constrained")
    captured = [routing["gate_captured"], routing["random_captured"]]
    for axis, names, values, colors in [
        (left, ["Confidence gate", "Seeded random"], captured, ["#07817d", "#86a7be"]),
        (
            right,
            ["Tier 1", "Override cascade"],
            [
                reliability["pilot_detection"]["binary"]["tier1_macro_f1"],
                reliability["pilot_detection"]["binary"]["cascade_macro_f1"],
            ],
            ["#07817d", "#bd7737"],
        ),
    ]:
        bars = axis.barh(names, values, color=colors, height=0.46)
        axis.invert_yaxis()
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.bar_label(bars, fmt="%g" if axis is left else "%.4f", padding=5)
    left.set(
        xlim=(0, routing["errors"] * 1.13),
        xlabel="Tier-1 errors captured",
        title=f"Equal routing count | {routing['n']:,} flows",
    )
    right.set(
        xlim=(0, 1.13),
        xlabel="Binary macro-F1",
        title=f"Paired decisions | {reliability['n_flows']:,} flows",
    )
    fig.savefig(figures / "submission_routing_quality.png", dpi=175)
    plt.close(fig)


def _architecture(figures: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.7))
    fig.patch.set_facecolor("#f3f8fb")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(
        0.02,
        0.93,
        "Cascade-XID inference pipeline",
        fontsize=23,
        weight="bold",
        color="#10283c",
    )

    def card(
        x: float, y: float, w: float, label: str, detail: str, accent: str
    ) -> None:
        box = FancyBboxPatch(
            (x, y),
            w,
            0.22,
            boxstyle="round,pad=0.004,rounding_size=0.02",
            facecolor="white",
            edgecolor=accent,
            linewidth=1.7,
        )
        ax.add_patch(box)
        ax.text(x + 0.014, y + 0.15, label, fontsize=12, weight="bold", color="#10283c")
        ax.text(
            x + 0.014, y + 0.047, detail, fontsize=9.6, color="#344e62", linespacing=1.4
        )

    def arrow(start: tuple[float, float], end: tuple[float, float]) -> None:
        ax.annotate(
            "",
            end,
            start,
            arrowprops={"arrowstyle": "-|>", "color": "#087a7a", "lw": 1.8},
        )

    card(
        0.02,
        0.58,
        0.17,
        "Network flow",
        "CSV features\nTrain-fitted transform",
        "#97b5c8",
    )
    card(
        0.23,
        0.58,
        0.19,
        "Tier 1",
        "Multiclass XGBoost\nIsotonic calibration",
        "#97b5c8",
    )
    card(
        0.46,
        0.58,
        0.19,
        "Confidence gate",
        "Confidence or entropy\ncutoffs from validation",
        "#088680",
    )
    card(
        0.79,
        0.58,
        0.19,
        "Analyst record",
        "Verdict, evidence\nand defensive action",
        "#088680",
    )
    card(
        0.46,
        0.13,
        0.31,
        "Tier 2",
        "Tree SHAP and local retrieval\nOllama and grounded-output validation",
        "#088680",
    )
    arrow((0.19, 0.69), (0.23, 0.69))
    arrow((0.42, 0.69), (0.46, 0.69))
    arrow((0.65, 0.69), (0.79, 0.69))
    arrow((0.55, 0.58), (0.55, 0.35))
    arrow((0.77, 0.24), (0.87, 0.58))
    ax.text(0.67, 0.728, "Direct verdict", fontsize=9, color="#087a7a")
    ax.text(0.567, 0.445, "Escalated", fontsize=9, color="#087a7a")
    ax.text(
        0.02,
        0.055,
        "Live defaults to explanation first. Failed validation requests human review.",
        fontsize=9.4,
        color="#344e62",
    )
    fig.savefig(
        figures / "submission_architecture.png",
        dpi=180,
        bbox_inches="tight",
        pad_inches=0.16,
    )
    plt.close(fig)


def render(config: Config) -> None:
    """Write the final data, model, and experiment comparison and regenerate its figures."""
    reports = PROJECT_ROOT / config.paths.reports
    figures = PROJECT_ROOT / config.paths.figures
    figures.mkdir(parents=True, exist_ok=True)

    def read(name: str) -> dict:
        path = reports / f"{name}.json"
        return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}

    benchmark, classes = read("tier1_benchmark"), read("tier1_class_results")
    dataset, seed = benchmark["dataset"], classes["served_seed"]
    split = read("split_summary")[dataset]
    reliability = read("tier2_reliability_full")
    routing = read("e3_error_capture")
    e2, e3, e4, e5 = (read(f"e{i}") for i in (2, 3, 4, 5))
    model_identity = classes["chosen_default"] | {"seed": seed}
    served = next(
        b
        for b in benchmark["runs"]
        if all(b[key] == value for key, value in model_identity.items())
    )
    metrics = served["test"]
    gate = next(
        row
        for row in read("gate_report")["runs"]
        if all(row[key] == value for key, value in model_identity.items())
    )
    p10 = gate["test"]["profiles"]["p10"]
    cal = next(
        row
        for row in read("calibration_report")["runs"]
        if all(row[key] == value for key, value in model_identity.items())
    )["metrics"]["test"]
    prompt = read("prompt_comparison")["splits"]["val"]["arms"]
    original_acceptance, compact_acceptance = (
        prompt[key]["accepted"] for key in ("original", "compact")
    )
    always_on = e3["arms"]["always_on_random_subsample"]
    input_estimate = always_on["always_on_extrapolation_per_1000_flows"][
        "prompt_tokens"
    ]
    output_estimate = always_on["always_on_extrapolation_per_1000_flows"][
        "output_tokens"
    ]
    capture_lo, capture_hi = routing["gate_minus_random_capture_ci"]
    order = ["train", "val", "calibration", "test"]
    lines = [
        "# Cascade-XID submission results",
        "",
        "This research prototype uses a local, confidence-gated intrusion detection cascade. "
        "The comparison separates full-test Tier-1 and routing measurements from the frozen real-generation sample.",
        "",
        "## Data and protocol",
        "",
        f"CICIDS2017 supplied {split['cleaning']['rows_in']:,} rows before cleaning. Removing {split['cleaning']['duplicate_rows_removed']:,} exact duplicates left "
        f"{split['cleaning']['rows_out']:,} flows, including the {split['zeroday_rows']} withheld rows. The fitted pipeline uses {split['n_features']} features.",
        "",
        "| Canonical class | Train | Validation | Calibration | Test |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label in sorted(split["counts"]["test"]):
        row = " | ".join(f"{split['counts'][key].get(label, 0):,}" for key in order)
        lines.append(f"| {label} | {row} |")
    totals = " | ".join(f"{split['rows'][key]:,}" for key in order)
    lines.append(f"| **Total** | {totals} |")
    lines.extend(
        [
            "",
            "The known-class split is 60/10/10/20. Fit preprocessing and models on train, tune and select on validation, fit isotonic calibration on calibration rows, and fit gate thresholds on validation. The test split supplies reporting evidence. [Split artifact](split_summary.json).",
            "",
            "![Two-tier inference architecture](figures/submission_architecture.png)",
            "",
            "## Baselines and class performance",
            "",
            "| Task | Model | Test accuracy | Macro precision | Macro recall | Macro-F1 | Validation-row p95 latency |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    names = {"random_forest": "Random Forest", "xgboost": "XGBoost", "mlp": "MLP"}
    for row in benchmark["aggregates"]:
        m, sd = row["mean"], row["std"]
        lines.append(
            f"| {row['task']} | {names[row['family']]} | {m['test.accuracy']:.3%} | {m['test.macro_precision']:.4f} | {m['test.macro_recall']:.4f} | {m['test.macro_f1']:.4f} ± {sd['test.macro_f1']:.5f} | {m['latency.p95_ms']:.3f} ms |"
        )
    lo, hi = classes["served_test_macro_f1_ci"]
    lines.extend(
        [
            "",
            f"The table reports three-seed means with the between-seed standard deviation for macro-F1. The served seed ({seed}) achieved {metrics['accuracy']:.3%} accuracy and {metrics['macro_f1']:.4f} macro-F1 (95% CI {lo:.4f} to {hi:.4f}). [Benchmark](tier1_benchmark.json) and [class intervals](tier1_class_results.json).",
            "![Multiclass baseline confusion matrices](figures/submission_confusion.png)",
            "",
            "## Calibration, routing, and final decisions",
            "",
            "| Test probability score | Raw | Isotonic |",
            "| --- | ---: | ---: |",
        ]
    )
    for key, label in (
        ("ece", "ECE"),
        ("brier", "Brier score"),
        ("log_loss", "Log loss"),
    ):
        lines.append(
            f"| {label} | {cal['raw'][key]:.7f} | {cal['calibrated'][key]:.7f} |"
        )
    decision = reliability["pilot_detection"]["binary"]
    dlo, dhi = decision["paired_cascade_minus_tier1_f1_ci"]
    glo, ghi = e3["paired_gate_minus_random_binary_macro_f1_ci"]
    lines.extend(
        [
            "",
            f"The p10 gate escalated {p10['escalation_rate']:.2%} of the full test split. At {routing['escalations_per_policy']:,} routes each, it captured {routing['gate_captured']}/{routing['errors']} Tier-1 errors versus {routing['random_captured']}/{routing['errors']} for seeded random routing. The paired capture gain 95% CI was {capture_lo * 100:.2f} to {capture_hi * 100:.2f} percentage points. [Calibration](calibration_report.json), [gate](gate_report.json), and [equal-count routing](e3_error_capture.json).",
            "",
            f"On {reliability['n_flows']:,} frozen flows, binary accuracy fell from {decision['tier1_accuracy']['rate']:.2%} to {decision['cascade_accuracy']['rate']:.2%} and binary macro-F1 fell from {decision['tier1_macro_f1']:.4f} to {decision['cascade_macro_f1']:.4f} with overrides. The paired macro-F1 change interval was {dlo:+.4f} to {dhi:+.4f}. The policy introduced {decision['error_changes']['errors_introduced']} binary errors and corrected {decision['error_changes']['errors_corrected']}. [Generation audit](tier2_reliability_full.json).",
            "",
            f"E3 assigned {e3['arms']['full']['original_attempts']} attempts to each routing policy. Gated minus random final binary macro-F1 had a paired 95% CI of {glo:+.4f} to {ghi:+.4f}. Exact token-matched quality was not measured because an observed first-call token count was missing. [E3](e3.json).",
            "",
            "![Routing error capture and final detection](figures/submission_routing_quality.png)",
            "",
            "## Resource trade-offs",
            "",
            "| Gate | Escalation | Original tokens / 1,000 flows | Recorded batch p95 | Serial replay p95 estimate | Binary macro-F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, arm in e2["arms"].items():
        lines.append(
            f"| {name} | {arm['escalation']['rate']:.2%} | {arm['per_1000_original_tokens']:,.0f} | {arm['batch_response_latency_ms']['p95']/1000:.2f} s | {arm['uncached_batch_response_replay_ms']['p95']/1000:.2f} s | {arm['binary']['macro_f1']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Recorded batch latency includes cache hits. Serial replay adds the original observed durations of cached calls. The always-on arm used {always_on['subsample_n']} sampled flows. Its estimate per 1,000 flows was {input_estimate['estimate']:,.0f} input tokens and {output_estimate['estimate']:,.0f} output tokens. Monetary cost is not measured. [Profiles](e2.json) and [always-on subsample](e3.json).",
            "",
            "![Quality vs original generation tokens](figures/e2_quality_vs_tokens.png)",
            "",
            "## Ablations, explanation reliability, and unseen classes",
            "",
        ]
    )
    if e4.get("status") == "complete":
        lines.extend(
            [
                f"E4 varied the SHAP and retrieval inputs on the same {e4['ablation_scope']['fixed_routed_subset']} routed cases. Each result scores the full {e4['n']:,}-flow sample, where other flows retain Tier 1. [E4](e4.json).",
                "",
                "| E4 arm | Binary macro-F1 | Fallbacks |",
                "| --- | ---: | ---: |",
            ]
        )
        lines.extend(
            f"| {name} | {arm['binary']['macro_f1']:.4f} | {arm['fallbacks']} |"
            for name, arm in e4["arms"].items()
        )
    else:
        lines.append("E4 full ablation results are not measured in a completed run.")
    z = e5["zero_day_escalation"]
    retrieval = read("retrieval_eval")["held_out"]
    port = read("port_ablation")
    returned, retry = reliability["returned_json_object"], reliability["retry"]
    lines.extend(
        [
            "",
            f"The original frozen generation run fell back on {reliability['fallback']['count']}/{reliability['n_escalated']} escalations. The compact prompt accepted {compact_acceptance['rate'] * compact_acceptance['n']:.0f}/{compact_acceptance['n']} on the small validation trial versus {original_acceptance['rate'] * original_acceptance['n']:.0f}/{original_acceptance['n']} for the original. The live UI preserves Tier-1 classification by default. [Reliability](tier2_reliability_full.json) and [prompt trial](prompt_comparison.json).",
            "",
            f"The original run returned JSON objects on {returned['count']}/{returned['n']} returned responses and retried {retry['count']}/{retry['n']} routes. The {reliability['n_attempts']:,} attempted calls recorded {reliability['prompt_tokens']:,} input tokens and {reliability['output_tokens']:,} output tokens. Call p95 was {reliability['latency_ms_p95'] / 1000:.2f} s. Grounding rate is unmeasured because the final outputs emitted no technique IDs. [Reliability](tier2_reliability_full.json).",
            "",
            f"Held-out Recall@3 was {retrieval['recall_at_3']:.2%} across {retrieval['n_queries']} provisionally labeled queries. Removing destination port changed the served-seed macro-F1 from {port['with_port']['macro_f1']:.4f} to {port['without_port']['macro_f1']:.4f}. [Retrieval](retrieval_eval.json) and [port ablation](port_ablation.json).",
            "",
            f"The {z['n']}-flow unseen-class holdout escalated {z['count']} ({z['rate']:.1%}, 95% CI {z['ci'][0]:.1%} to {z['ci'][1]:.1%}). All routed cases required human review. [E5](e5.json).",
            "",
            "## Limitations",
            "",
            "The within-capture split and destination-port shortcut may overstate generalization. The unseen-class holdout and prompt study are small. The retrieval query set and ATT&CK labels need independent human review. Human usefulness ratings, monetary cost, exact token-matched final quality and second-dataset performance are not measured. The measured final override policy degraded binary detection on the frozen sample.",
            "",
            "[Objective scorecard](../docs/16_research_objectives.md) · [PPT update guide](../docs/18_ppt_update_guide.md) · [Examiner walkthrough](../docs/17_review_guide.md)",
        ]
    )
    class_table = [
        "",
        "| Served-seed class | Support | Precision | Recall | F1 | Recall bootstrap 95% CI |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, row in classes["per_class"].items():
        lo, hi = row["served_seed_recall_ci"]
        scores = metrics["per_class"][label]
        class_table.append(
            f"| {label} | {row['support']:,} | {scores['precision']:.2%} | {row['served_seed_recall']:.2%} | {scores['f1']:.4f} | {lo:.2%} to {hi:.2%} |"
        )
    marker = lines.index(
        "![Multiclass baseline confusion matrices](figures/submission_confusion.png)"
    )
    lines[marker:marker] = class_table + [""]
    (reports / "submission.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    _confusion(figures, benchmark, seed)
    _research(figures, routing, reliability)
    _architecture(figures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    render(load_config(parser.parse_args().config))
