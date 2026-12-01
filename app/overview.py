"""Measured overview and two-tier architecture for the SOC workspace."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Callable

import altair as alt
import pandas as pd
import requests
import streamlit as st

from app.data import read_report, selected_run
from app.visuals import BLUE, CYAN, EMERALD, render_chart
from src.config import PROJECT_ROOT, Config


def percent(value: float | None, digits: int = 2) -> str:
    """Format artifact-backed rates, including a missing measurement."""
    return f"{value:.{digits}%}" if isinstance(value, (float, int)) else "Not measured"


@st.cache_data(ttl=20, show_spinner=False)
def ollama_status(base_url: str, tag: str) -> tuple[bool, bool]:
    """Check the configured server and model tag from the local tags endpoint."""
    try:
        reply = requests.get(base_url.rstrip("/") + "/api/tags", timeout=1.5)
        reply.raise_for_status()
        return True, any(m.get("name") == tag for m in reply.json().get("models", []))
    except (requests.RequestException, ValueError, AttributeError, TypeError):
        return False, False


def _status_row(label: str, ready: bool, unavailable: str = "Unavailable") -> None:
    state = "Available" if ready else unavailable
    style = "ready" if ready else "missing"
    st.markdown(
        f'<div class="soc-status"><span>{escape(label)}</span>'
        f'<span class="soc-tag {style}">{escape(state)}</span></div>',
        unsafe_allow_html=True,
    )


def render_overview(
    cfg: Config, reports: Path, has_replay: bool, navigate: Callable[[str], None]
) -> None:
    """Display held-out traffic, benchmark, routing, and live availability."""
    benchmark = read_report(reports / "tier1_benchmark.json")
    classes = read_report(reports / "tier1_class_results.json")
    fit = selected_run(benchmark, classes)
    metrics = fit.get("test", {})
    routing = read_report(reports / "e3_error_capture.json")
    st.title("Detection overview")
    st.caption("CICIDS2017 | Held-out Tier-1 benchmark and calibrated routing")
    if not metrics:
        st.warning("Tier-1 benchmark report unavailable.")
    matrix = metrics.get("confusion_matrix", {})
    families = []
    if matrix.get("matrix"):
        counts = pd.DataFrame(matrix["matrix"], columns=matrix["labels"]).sum(axis=0)
        families = [
            {
                "Class": name,
                "Flows": int(count),
                "Group": "Normal" if name == "Normal" else "Attack family",
            }
            for name, count in counts.items()
        ]
    n = metrics.get("n_samples")
    routes, base_n = routing.get("escalations_per_policy"), routing.get("n")
    attack_counts = sum(
        row["Flows"] for row in families if row["Group"] == "Attack family"
    )
    cols = st.columns(5)
    cols[0].metric("Test flows", f"{n:,}" if n else "Not measured")
    cols[1].metric(
        "Attack-label predictions", f"{attack_counts:,}" if families else "Not measured"
    )
    cols[2].metric("Tier-1 accuracy", percent(metrics.get("accuracy")))
    cols[3].metric("Tier-1 macro-F1", percent(metrics.get("macro_f1")))
    cols[4].metric(
        "p10 escalation",
        percent(routes / base_n if routes is not None and base_n else None),
    )

    signals, health = st.columns([2.15, 1], gap="medium")
    with signals, st.container(border=True):
        st.subheader("Traffic distribution")
        st.caption("Predicted classes on the full Tier-1 test split")
        if families:
            view = st.radio(
                "Traffic classes", ["All classes", "Attack families"], horizontal=True
            )
            data = pd.DataFrame(families)
            if view == "Attack families":
                data = data[data["Group"].eq("Attack family")]
            if not data.empty:
                chart = (
                    alt.Chart(data)
                    .mark_bar(size=18, cornerRadiusEnd=5)
                    .encode(
                        x=alt.X("Flows:Q", axis=alt.Axis(format="~s")),
                        y=alt.Y("Class:N", sort="-x", title=None),
                        color=alt.Color(
                            "Group:N",
                            legend=None,
                            scale=alt.Scale(
                                domain=["Normal", "Attack family"],
                                range=[EMERALD, CYAN],
                            ),
                        ),
                        tooltip=["Class", alt.Tooltip("Flows:Q", format=",")],
                    )
                    .properties(height=max(165, 29 * len(data)))
                )
                render_chart(chart)
            else:
                st.info("Attack-family counts are not measured for this fit.")
        else:
            st.info("Traffic distribution: not measured in the available artifacts.")
    with health, st.container(border=True):
        st.subheader("System status")
        server, model = ollama_status(cfg.llm.base_url, cfg.llm.model)
        weights = fit.get("model_path", "").replace(chr(92), "/")
        _status_row(
            "Tier-1 weights", bool(weights and (PROJECT_ROOT / weights).is_file())
        )
        _status_row(
            "Local retrieval index", (PROJECT_ROOT / cfg.rag.index_path).is_file()
        )
        _status_row("Local Ollama", server, "Offline")
        _status_row(cfg.llm.model, model)
        _status_row("Recorded demonstration", has_replay)
        st.button(
            "Open system architecture", on_click=navigate, args=("System Architecture",)
        )

    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.subheader("Errors captured at equal routing volume")
        errors = routing.get("errors", 0)
        if errors:
            data = pd.DataFrame(
                [
                    {
                        "Policy": label,
                        "Captured": routing[key],
                        "Share": routing[key] / errors,
                    }
                    for label, key in [
                        ("Confidence gate", "gate_captured"),
                        ("Seeded random", "random_captured"),
                    ]
                ]
            )
            chart = (
                alt.Chart(data)
                .mark_bar(size=16, cornerRadiusEnd=5)
                .encode(
                    x=alt.X(
                        "Share:Q",
                        title="Share of Tier-1 errors",
                        axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, 1]),
                    ),
                    y=alt.Y("Policy:N", title=None, sort=None),
                    color=alt.Color(
                        "Policy:N", legend=None, scale=alt.Scale(range=[CYAN, BLUE])
                    ),
                    tooltip=[
                        "Policy",
                        "Captured",
                        alt.Tooltip("Share:Q", format=".2%"),
                    ],
                )
                .properties(height=88)
            )
            render_chart(chart)
            st.caption(f"{routes:,} routes per policy | {errors:,} total Tier-1 errors")
        else:
            st.info("Error capture: not measured in the available artifacts.")
    with right, st.container(border=True):
        st.subheader("Tier-2 reliability")
        llm = read_report(reports / "tier2_reliability_full.json") or read_report(
            reports / "tier2_reliability.json"
        )
        fallback = llm.get("fallback", {})
        st.metric(
            "Human-review fallbacks",
            f"{fallback['count']:,} / {fallback['n']:,}"
            if "count" in fallback
            else "Not measured",
        )
        if llm.get("n_flows"):
            st.caption(
                f"Original generation policy | {llm['n_flows']:,} evaluated flows"
            )
        st.button(
            "Review recorded traffic",
            type="primary",
            on_click=navigate,
            args=("Traffic Analysis",),
        )


def render_architecture() -> None:
    """Explain the direct and escalation paths with an interactive stage selector."""
    st.markdown(
        """
<div class="soc-route">
  <div><b>1. Network flow</b><span>CSV features and fitted preprocessing</span></div>
  <div><b>2. Tier 1</b><span>Multiclass scores and calibration</span></div>
  <div><b>3. Confidence gate</b><span>Direct verdict or escalation</span></div>
  <div><b>4. Tier 2</b><span>Escalations only: SHAP, retrieval and Ollama</span></div>
  <div><b>5. Analyst record</b><span>Decision, evidence and next action</span></div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.caption(
        "Direct route: gate to analyst record. Escalated route: gate through Tier 2 to analyst record."
    )
    stages = {
        "Input": "Network-flow features pass through the train-fitted preprocessor. A ready validation sample can also supply transformed features.",
        "Tier 1": "The served XGBoost classifier estimates the traffic class. The fitted calibrator adjusts probabilities for the gate.",
        "Confidence gate": "Direct routes skip Tier 2 and produce the analyst record. The gate can escalate when confidence is low or predictive entropy is high.",
        "Tier 2": "The pipeline attributes the predicted class with Tree SHAP, retrieves local reference passages and validates the Ollama response.",
        "Output": "The analyst record includes the final classification, calibrated Tier-1 confidence, evidence identifiers and a defensive next step.",
    }
    stage = st.radio("Inspect a stage", list(stages), horizontal=True)
    with st.container(border=True):
        st.markdown(f"**{stage}**")
        st.write(stages[stage])
