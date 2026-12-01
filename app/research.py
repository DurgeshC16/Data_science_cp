"""Interactive panels for published Cascade-XID experiment reports."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.data import read_report, selected_run


def render_research(reports: Path) -> None:
    """Display aggregate calibration, routing, Tier-2, retrieval and zero-day evidence."""
    st.title("Research evidence")
    st.caption(
        "Reported splits, denominators and observed limitations accompany each comparison."
    )
    a, b, c = st.tabs(
        ["Calibration and routing", "Tier 2 and retrieval", "Unseen attack classes"]
    )
    with a:
        _routing(reports)
    with b:
        _tier2(reports)
    with c:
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
        figure = reports / "figures" / "tier1_reliability_multiclass_xgboost.png"
        if figure.is_file():
            st.image(str(figure), use_column_width=True)
    cost = read_report(reports / "e3.json")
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
            "Exact token-matched final quality is not measured in the available reports."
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
        st.altair_chart(chart.properties(height=140), use_container_width=True)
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
    e2 = read_report(reports / "e2.json")
    if e2.get("status") == "complete":
        st.subheader("Quality versus tokens")
        figure = reports / "figures" / "e2_quality_vs_tokens.png"
        if figure.is_file():
            st.image(str(figure), use_column_width=True)
        st.caption(
            "The plotted expense is measured generation tokens. Monetary cost is unavailable."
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
