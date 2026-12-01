"""Interactive panels for published Cascade-XID experiment reports."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.data import read_report, selected_run
from app.visuals import BLUE, CYAN, EMERALD, render_chart


def render_research(reports: Path) -> None:
    """Display aggregate calibration, routing, Tier-2, retrieval and zero-day evidence."""
    st.subheader("Research evidence")
    st.caption(
        "Reported splits, denominators and observed limitations accompany each comparison."
    )
    a, b, c, d = st.tabs(
        [
            "Calibration and routing",
            "Tier 2 and retrieval",
            "Latency and ablations",
            "Unseen attacks",
        ]
    )
    with a:
        _routing(reports)
    with b:
        _tier2(reports)
    with c:
        _efficiency(reports)
    with d:
        _zero_day(reports)


def _routing(reports: Path) -> None:
    gate = read_report(reports / "gate_report.json")
    classes = read_report(reports / "tier1_class_results.json")
    test = selected_run(
        gate | {"chosen_default": classes.get("chosen_default") or {}}, classes
    ).get("test", {})
    if test:
        st.subheader("Escalation profiles")
        data = pd.DataFrame(
            [
                {
                    "Profile": name,
                    "Escalated": v["n_escalated"],
                    "Escalation rate": v["escalation_rate"],
                    "Errors captured": v["n_errors_captured"],
                    "Total errors": v["n_tier1_errors"],
                }
                for name, v in test["profiles"].items()
            ]
        )
        st.dataframe(
            data,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Escalation rate": st.column_config.NumberColumn(format="%.4f"),
            },
        )
    cal = read_report(reports / "calibration_report.json")
    run = selected_run(
        cal | {"chosen_default": classes.get("chosen_default") or {}}, classes
    )
    if run:
        st.subheader("Probability calibration")
        metrics = run["metrics"]["test"]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Measure": key,
                        "Before": metrics["raw"][key],
                        "After": metrics["calibrated"][key],
                    }
                    for key in ("ece", "brier", "log_loss")
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        curve = run.get("reliability_curve_test", {})
        points = [
            {"Variant": name.title(), "Confidence": x, "Accuracy": y, "Flows": int(n)}
            for name, values in curve.items()
            for x, y, n in zip(
                values["confidence"], values["accuracy"], values["count"]
            )
        ]
        if points:
            base = (
                alt.Chart(pd.DataFrame(points))
                .mark_line(point=True)
                .encode(
                    x=alt.X(
                        "Confidence:Q",
                        scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%"),
                    ),
                    y=alt.Y(
                        "Accuracy:Q",
                        scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%"),
                    ),
                    color=alt.Color("Variant:N", scale=alt.Scale(range=[CYAN, BLUE])),
                    tooltip=[
                        "Variant",
                        alt.Tooltip("Confidence:Q", format=".1%"),
                        alt.Tooltip("Accuracy:Q", format=".1%"),
                        "Flows",
                    ],
                )
            )
            diagonal = (
                alt.Chart(pd.DataFrame({"Confidence": [0, 1], "Accuracy": [0, 1]}))
                .mark_line(color="#738aa3", strokeDash=[5, 5])
                .encode(x="Confidence:Q", y="Accuracy:Q")
            )
            render_chart((diagonal + base).properties(height=244))
    cost = read_report(reports / "e3.json")
    if cost.get("status") == "complete":
        st.subheader("Gated versus random final quality")
        arms = cost.get("arms", {})
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Policy": name,
                        "Binary macro-F1": arms[key]["binary"]["macro_f1"],
                        "Attempts": arms[key].get("original_attempts"),
                    }
                    for name, key in (
                        ("Confidence gate", "full"),
                        ("Seeded random", "random"),
                    )
                    if key in arms
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        lo, hi = cost["paired_gate_minus_random_binary_macro_f1_ci"]
        st.caption(
            f"{cost['n']:,} frozen flows | Paired 95% interval for macro-F1 difference {lo:+.4f} to {hi:+.4f}"
        )
    control = cost.get("equal_token_cost_sensitivity", {})
    if cost.get("status") == "complete" and control.get("status") == "measured":
        st.subheader("Exact token-matched first attempts")
        rows = [
            {
                "Policy": name,
                "Escalations": values["escalations"],
                "Input tokens": values["input_tokens"],
                "Output tokens": values["output_tokens"],
                "Macro-F1": values["binary"]["macro_f1"],
            }
            for name, values in control["arms"].items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        lo, hi = control["paired_gate_minus_random_macro_f1_ci"]
        st.caption(
            f"Paired gated-minus-random macro-F1 95% interval {lo:+.4f} to {hi:+.4f}. Matched replay conditions on observed token length."
        )
    else:
        st.info(
            f"Exact token-matched quality: not measured. {control.get('reason', '')}".strip()
        )


def _tier2(reports: Path) -> None:
    pilot = read_report(reports / "tier2_reliability_full.json")
    if not pilot:
        pilot = read_report(reports / "tier2_reliability.json")
    if pilot.get("n_escalated"):
        st.subheader(f"Real-model reliability · {pilot['n_flows']:,} flows")
        rows = []
        for label, key in [
            ("JSON object", "returned_json_object"),
            ("Retried", "retry"),
            ("Fallback", "fallback"),
        ]:
            rate = pilot[key]
            rows.append(
                {
                    "Metric": label,
                    "Fraction": rate["rate"],
                    "Count": rate["count"],
                    "Denominator": rate["n"],
                }
            )
        chart = (
            alt.Chart(pd.DataFrame(rows))
            .mark_bar(size=30, color="#48dce4")
            .encode(
                x=alt.X(
                    "Fraction:Q",
                    axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1]),
                ),
                y=alt.Y("Metric:N", sort=None, title=None),
                tooltip=["Metric", "Count", "Denominator"],
            )
        )
        render_chart(chart.properties(height=140))
        parts = st.columns(3)
        parts[0].metric("Original input tokens", f"{pilot['prompt_tokens']:,}")
        parts[1].metric("Original output tokens", f"{pilot['output_tokens']:,}")
        parts[2].metric(
            "Backend p95",
            f"{pilot['latency_ms_p95']/1000:.2f} s"
            if isinstance(pilot["latency_ms_p95"], (float, int))
            else "Not measured",
        )
        st.caption(
            "Retry and fallback are per escalation. JSON-object rate is per returned response. Grounding rate uses only emitted IDs."
        )
        paired = pilot.get("pilot_detection", {}).get("binary", {})
        if paired:
            st.subheader("Final detection quality")
            baseline, cascade, difference = st.columns(3)
            baseline.metric("Tier-1 binary macro-F1", f"{paired['tier1_macro_f1']:.4f}")
            cascade.metric(
                "Override binary macro-F1", f"{paired['cascade_macro_f1']:.4f}"
            )
            changes = paired.get("error_changes") or {}
            difference.metric(
                "New binary errors",
                f"{changes['errors_introduced']:,}"
                if "errors_introduced" in changes
                else "Not measured",
            )
            if paired.get("paired_cascade_minus_tier1_f1_ci"):
                lo, hi = paired["paired_cascade_minus_tier1_f1_ci"]
                st.caption(
                    f"Same {pilot['n_flows']:,} recorded flows | 95% paired interval for macro-F1 change {lo:+.4f} to {hi:+.4f}. Human review counts as a binary alert."
                )
    experiment = read_report(reports / "prompt_comparison.json")
    if experiment.get("splits"):
        st.subheader("Versioned prompt comparison")
        rows = []
        for name, split in experiment["splits"].items():
            for arm, values in split["arms"].items():
                rows.append(
                    {
                        "Split": name,
                        "Variant": arm,
                        "Routed flows": split["n"],
                        "Accepted": round(values["accepted"]["rate"] * split["n"]),
                        "Prompt tokens": values["prompt_tokens"],
                        "Output tokens": values["output_tokens"],
                        "Validated IDs": values["validated_ids"],
                    }
                )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(
            "Calibration and validation flows were used for the prompt study. Held-out test results use their separately recorded configuration."
        )
    r = read_report(reports / "retrieval_eval.json").get("held_out")
    if r:
        st.subheader("Held-out retrieval")
        st.write(
            f"Recall@3 {r['recall_at_3']:.1%} across {r['n_queries']} queries. The query labels await independent review."
        )


def _seconds(value: object) -> float | None:
    return value / 1000 if isinstance(value, (int, float)) else None


def _efficiency(reports: Path) -> None:
    e2 = read_report(reports / "e2.json")
    st.subheader("Latency and generation budget")
    if e2.get("status") == "complete":
        data = pd.DataFrame(
            [
                {
                    "Profile": arm,
                    "Tokens per 1,000 flows": stats["per_1000_original_tokens"],
                    "Binary macro-F1": stats["binary"]["macro_f1"],
                    "Original call p95 (s)": _seconds(
                        stats.get("original_call_latency_p95_ms")
                    ),
                    "Recorded batch p95 (s)": _seconds(
                        (stats.get("batch_response_latency_ms") or {}).get("p95")
                    ),
                    "Serial replay p95 estimate (s)": _seconds(
                        (stats.get("uncached_batch_response_replay_ms") or {}).get(
                            "p95"
                        )
                    ),
                    "Escalation": stats["escalation"]["rate"],
                }
                for arm, stats in e2["arms"].items()
                if "per_1000_original_tokens" in stats
            ]
        )
        if not data.empty:
            chart = (
                alt.Chart(data)
                .mark_circle(size=150)
                .encode(
                    x=alt.X("Tokens per 1,000 flows:Q", axis=alt.Axis(format="~s")),
                    y=alt.Y("Binary macro-F1:Q", scale=alt.Scale(zero=False)),
                    color=alt.Color(
                        "Profile:N", scale=alt.Scale(range=[CYAN, BLUE, EMERALD])
                    ),
                    tooltip=list(data.columns),
                )
                .properties(height=205)
            )
            render_chart(chart)
            st.dataframe(
                data.style.format(precision=4, na_rep="Not measured"),
                hide_index=True,
                use_container_width=True,
            )
        st.caption(
            (
                "Token counts use original generation telemetry. Recorded batch latency includes cache hits. "
                "Serial replay p95 is an estimate using original call durations. Monetary cost is not measured."
            )
        )
    else:
        st.info(
            "Full gate-profile latency and cost comparison: not measured in a completed report."
        )

    st.subheader("Ablation results")
    port = read_report(reports / "port_ablation.json")
    if port:
        st.dataframe(
            pd.DataFrame(
                [
                    {"Tier-1 features": title, "Macro-F1": port[key]["macro_f1"]}
                    for title, key in (
                        ("Full features", "with_port"),
                        ("Destination port removed", "without_port"),
                    )
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        lo, hi = port["with_minus_without_macro_f1_ci"]
        st.caption(
            f"Port ablation on the test split | Paired 95% interval {lo:+.4f} to {hi:+.4f}"
        )
    gate = read_report(reports / "e3_gate_ablations.json")
    if gate.get("routing_ablations"):
        with st.expander("Gate and calibration variants"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Variant": name.replace("_", " / "),
                            "Escalation": v["escalation"]["rate"],
                            "Error capture": v["error_capture"]["rate"],
                            "Observed Tier-1 errors": v["error_capture"]["n"],
                        }
                        for name, v in gate["routing_ablations"].items()
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
    e4 = read_report(reports / "e4.json")
    if e4.get("status") == "complete":
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Tier-2 variant": name.replace("_", " "),
                        "Binary macro-F1": arm["binary"]["macro_f1"],
                        "Fallbacks": arm["fallbacks"],
                    }
                    for name, arm in e4["arms"].items()
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(f"Fixed routed subset | {e4['n']:,} test flows")
    else:
        pilot = read_report(reports / "e4_validator_pilot.json")
        st.info(
            "Full SHAP and retrieval ablations: not measured in a completed report."
        )
        if pilot:
            st.caption(
                "A separate validator-only replay is available in reports/e4_validator_pilot.json."
            )


def _zero_day(reports: Path) -> None:
    measure = read_report(reports / "e5.json")
    if not measure:
        st.warning("Zero-day evaluation report unavailable.")
        return
    st.subheader(f"Unseen-class evaluation · {measure['n']} flows")
    items = [
        {
            "Class": name,
            "Flows": values["n"],
            "Escalated": values["count"],
            "Rate": values["rate"],
        }
        for name, values in measure["class_escalation"].items()
    ]
    st.dataframe(pd.DataFrame(items), hide_index=True, use_container_width=True)
    human = measure["among_escalated"]["Needs Human Review"]
    st.metric("Human-review verdicts", f"{human['count']} of {human['n']} escalations")
    st.caption(
        "The withheld classes were absent from training. This small holdout measures behavior on these captures."
    )
