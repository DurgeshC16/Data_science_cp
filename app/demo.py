"""Cascade-XID research and analyst dashboard."""

from __future__ import annotations

import csv
import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import requests
import streamlit as st

from app.data import (
    export_records,
    read_recording,
    read_report,
    read_upload,
    selected_run,
)
from app.research import render_research
from src.config import PROJECT_ROOT, Config, load_config

RECORDED = "Recorded evaluation"
LIVE = "Live inference"
MODELS = {"xgboost": "XGBoost", "random_forest": "Random Forest", "mlp": "MLP"}
COLORS = ["#48dce4", "#4d96fc", "#4bdeb0", "#f5b55d", "#a892fa"]

_CSS = """
<style>
[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at 52% -22%, #143b59 0%, #0b1220 53%);
}
[data-testid="stSidebar"] { border-right: 1px solid #2a4057; background: #0d1828; }
[data-testid="stHeader"] { background: #0b1220; }
[data-testid="stDeployButton"] { display: none; }
.block-container { max-width: 1400px; padding-top: 2.6rem; }
[data-testid="stMetric"] {
    border: 1px solid #29445e; border-radius: 12px; padding: 0.9rem 1rem;
    background: #101e31; min-height: 108px;
}
[data-testid="stMetricValue"] { color: #5ee3e9; font-variant-numeric: tabular-nums; }
h1, h2, h3, [data-testid="stMetric"] {
    font-family: "Geist", "Inter", "Segoe UI", sans-serif;
    letter-spacing: -0.025em;
}
[data-testid="stCaptionContainer"] p { color: #a8bdd2; }
[data-testid="stText"] { white-space: pre-wrap; }
.cascade-flow {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: .7rem; margin: .65rem 0 1.15rem;
}
.cascade-stage { padding: .8rem 1rem; border: 1px solid #2a4561;
    border-top: 2px solid #48dce4; background: #101e31; border-radius: 9px; }
.cascade-stage b { display: block; color: #dce9f9; font-size: .99rem; }
.cascade-stage span { color: #a8bdd2; font-size: .87rem; }
</style>
"""


def _percent(value: Any, digits: int = 2) -> str:
    return f"{value:.{digits}%}" if isinstance(value, (float, int)) else "Not measured"


def _architecture() -> None:
    st.subheader("Cascade architecture")
    st.markdown(
        """
<div class="cascade-flow">
  <div class="cascade-stage"><b>Network flow</b><span>CSV features and train-fitted preprocessing</span></div>
  <div class="cascade-stage"><b>Tier 1</b><span>XGBoost and isotonic calibration</span></div>
  <div class="cascade-stage"><b>Confidence gate</b><span>Maximum probability and predictive entropy</span></div>
  <div class="cascade-stage"><b>Tier 2</b><span>Tree SHAP, local retrieval and Ollama</span></div>
  <div class="cascade-stage"><b>Analyst record</b><span>Validated decision, evidence and action</span></div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.caption(
        "The gate sends routine flows directly to the analyst record. Only escalated flows enter Tier 2."
    )


def _overview(reports: Path) -> None:
    benchmark = read_report(reports / "tier1_benchmark.json")
    classes = read_report(reports / "tier1_class_results.json")
    run = selected_run(benchmark, classes).get("test", {})
    routing = read_report(reports / "e3_error_capture.json")
    retrieval = read_report(reports / "retrieval_eval.json").get("held_out", {})
    fallback = read_report(reports / "tier2_reliability.json").get("fallback", {})
    zero_day = read_report(reports / "e5.json").get("zero_day_escalation", {})
    st.title("Detection overview")
    st.caption(
        "CICIDS2017 • held-out model measurements and real local-model evaluations"
    )
    if not run:
        st.warning("Tier-1 benchmark report unavailable.")
    tiles = st.columns(4)
    tiles[0].metric("Tier-1 accuracy", _percent(run.get("accuracy")))
    tiles[1].metric("Tier-1 macro-F1", _percent(run.get("macro_f1")))
    test_n = routing.get("n", 0)
    escalated = routing.get("escalations_per_policy", 0)
    tiles[2].metric("p10 escalation", _percent(escalated / test_n if test_n else None))
    errors = routing.get("errors", 0)
    tiles[3].metric(
        "Tier-1 errors routed",
        _percent(routing["gate_captured"] / errors if errors else None),
    )
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Confidence gate versus random")
        if errors:
            data = pd.DataFrame(
                {
                    "Policy": ["Confidence gate", "Seeded random"],
                    "Errors captured": [
                        routing["gate_captured"],
                        routing["random_captured"],
                    ],
                }
            )
            chart = (
                alt.Chart(data)
                .mark_bar(size=32, cornerRadiusEnd=5)
                .encode(
                    x=alt.X("Errors captured:Q", scale=alt.Scale(domain=[0, errors])),
                    y=alt.Y("Policy:N", sort=None, title=None),
                    color=alt.Color(
                        "Policy:N", legend=None, scale=alt.Scale(range=COLORS)
                    ),
                    tooltip=["Policy", "Errors captured"],
                )
            )
            st.altair_chart(chart.properties(height=132), use_container_width=True)
            lo, hi = routing["gate_minus_random_capture_ci"]
            st.caption(
                f"{escalated:,} routes per policy on {test_n:,} flows. Paired capture gain 95% CI {lo:.1%} to {hi:.1%}. This measures routing."
            )
    with right:
        st.subheader("Tier-2 evidence")
        rows = [
            (
                "Pilot fallback",
                f"{fallback.get('count', '—')} / {fallback.get('n', '—')} escalations",
            ),
            ("Held-out retrieval Recall@3", _percent(retrieval.get("recall_at_3"))),
            (
                "Unseen-class escalation",
                f"{zero_day.get('count', '—')} / {zero_day.get('n', '—')} flows",
            ),
        ]
        st.dataframe(
            pd.DataFrame(rows, columns=["Measure", "Result"]),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Retrieval labels await independent review. The 200-flow pilot and 47-flow unseen-class split are separate evaluations."
        )
    _architecture()


def _benchmark(reports: Path) -> None:
    st.title("Model benchmark")
    st.caption("Real CICIDS2017 test scores and validation-row inference latency")
    benchmark = read_report(reports / "tier1_benchmark.json")
    summary = read_report(reports / "tier1_class_results.json")
    if not benchmark.get("aggregates"):
        st.warning("The Tier-1 benchmark report is unavailable.")
        return
    task = st.radio("Classification task", ["multiclass", "binary"], horizontal=True)
    rows = [
        {
            "Model": MODELS.get(a["family"], a["family"]),
            "Accuracy": a["mean"]["test.accuracy"],
            "Macro precision": a["mean"]["test.macro_precision"],
            "Macro recall": a["mean"]["test.macro_recall"],
            "Macro-F1": a["mean"]["test.macro_f1"],
            "Macro-F1 SD": a["std"]["test.macro_f1"],
            "p95 latency (ms)": a["mean"]["latency.p95_ms"],
            "Batch flows/s": a["mean"]["batch_throughput.flows_per_sec"],
        }
        for a in benchmark["aggregates"]
        if a["task"] == task
    ]
    frame = pd.DataFrame(rows)
    c1, c2 = st.columns(2)
    for column, value in [(c1, "Macro-F1"), (c2, "p95 latency (ms)")]:
        with column:
            st.subheader(value)
            chart = (
                alt.Chart(frame)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y(f"{value}:Q", title=None),
                    color=alt.Color(
                        "Model:N", legend=None, scale=alt.Scale(range=COLORS)
                    ),
                    tooltip=["Model", alt.Tooltip(f"{value}:Q", format=".4f")],
                )
            )
            st.altair_chart(chart.properties(height=200), use_container_width=True)
    st.dataframe(frame.round(5), hide_index=True, use_container_width=True)
    st.caption(
        f"Means over {len(benchmark['benchmark_settings']['seeds']) if 'seeds' in benchmark['benchmark_settings'] else len(benchmark['aggregates'][0]['seeds'])} seeds. Model selection used validation macro-F1 and p95 latency."
    )
    family = st.selectbox(
        "Inspect confusion matrix", list(MODELS), format_func=MODELS.get
    )
    seed = summary.get("served_seed", benchmark["aggregates"][0]["seeds"][0])
    run = next(
        row
        for row in benchmark["runs"]
        if row["task"] == task and row["family"] == family and row["seed"] == seed
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        matrix = run["test"]["confusion_matrix"]
        cells = pd.DataFrame(
            matrix["matrix"], index=matrix["labels"], columns=matrix["labels"]
        )
        st.dataframe(
            cells.style.background_gradient(cmap="Blues", axis=None),
            use_container_width=True,
        )
        st.caption(
            f"{MODELS[family]} • seed {seed} • rows are true classes, columns are predictions."
        )
    with right:
        st.subheader("Per-class performance")
        recall = pd.DataFrame.from_dict(run["test"]["per_class"], orient="index")
        st.dataframe(recall.round(4), use_container_width=True)


def _requires_review(record: dict, detail: dict) -> bool:
    out = detail.get("tier2_output") or {}
    return bool(
        detail.get("fallback_used")
        or out.get("fallback_used")
        or out.get("classification") == "Needs Human Review"
        or record["final_classification"] == "Needs Human Review"
    )


def _review(records: list[dict], details: dict, stats: dict, mode: str) -> None:
    frame = pd.DataFrame(records)
    tiles = st.columns(4)
    tiles[0].metric("Scored flows", f"{len(records):,}")
    tiles[1].metric("Escalations", f"{frame['tier_reached'].eq(2).sum():,}")
    reviews = sum(
        _requires_review(record, details.get(record["flow_id"], {}))
        for record in records
    )
    tiles[2].metric("Human review", f"{reviews:,}")
    tiles[3].metric(
        "Backend attempts",
        f"{stats['llm_calls']:,}" if "llm_calls" in stats else "Unavailable",
    )
    if stats.get("tokens"):
        st.caption(
            f"Backend prompt / output tokens {stats['tokens']['prompt']:,} / {stats['tokens']['output']:,}. "
            f"Cache hits {stats.get('cache_hits', 0):,}. Tokens describe model calls during the recorded run."
        )
    routes = st.radio("Show flows", ["All", "Tier 1", "Tier 2"], horizontal=True)
    visible = (
        frame if routes == "All" else frame[frame["tier_reached"].eq(int(routes[-1]))]
    )
    st.dataframe(
        visible[
            [
                "flow_id",
                "final_classification",
                "confidence",
                "tier_reached",
                "llm_invoked",
            ]
        ],
        hide_index=True,
        use_container_width=True,
        column_config={
            "flow_id": "Flow identifier",
            "final_classification": "Decision",
            "confidence": st.column_config.ProgressColumn(
                "Tier-1 confidence", min_value=0, max_value=1, format="%.5f"
            ),
            "tier_reached": "Tier",
            "llm_invoked": "Called backend",
        },
    )
    if visible.empty:
        st.info("No flows match this route filter.")
        return
    json_data, csv_data = export_records(visible.to_dict("records"))
    export_id = hashlib.sha256(json_data.encode("utf8")).hexdigest()[:16]
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button(
        "Export filtered JSON",
        json_data,
        "cascade_results.json",
        "application/json",
        key=f"json-{export_id}",
    )
    d2.download_button(
        "Export filtered CSV",
        csv_data,
        "cascade_results.csv",
        "text/csv",
        key=f"csv-{export_id}",
    )
    key = st.selectbox(
        "Inspect a flow", visible["flow_id"].tolist(), key=f"inspect-{mode}"
    )
    record = next(row for row in records if row["flow_id"] == key)
    detail = details.get(key, {})
    out = detail.get("tier2_output") or {}
    st.subheader("Flow investigation")
    state = (
        "Human review required"
        if _requires_review(record, detail)
        else "Verdict issued"
    )
    if detail.get("fallback_used") or out.get("fallback_used"):
        state = "Validation fallback · Human review"
    c1, c2, c3 = st.columns(3)
    c1.metric("Final decision", record["final_classification"])
    c2.metric("Tier-1 confidence", _percent(record["confidence"], 3))
    c3.metric(
        "Predictive entropy",
        f"{detail['entropy']:.6f}" if "entropy" in detail else "Unavailable",
    )
    st.caption(
        f"Tier-1 prediction: {detail.get('tier1_verdict') or (record['final_classification'] if record['tier_reached'] == 1 else 'Unavailable')} · Gate: {'Escalated' if record['tier_reached'] == 2 else 'Accepted'} · {state}"
    )
    if record["tier_reached"] == 2:
        attempts = detail.get("attempts")
        elapsed = detail.get("elapsed_ms")
        time_text = f" | {elapsed / 1000:.2f} s" if elapsed is not None else ""
        st.caption(
            f"Tier-2 verdict: {out.get('classification', record['final_classification'])} · Attempts: {attempts if attempts is not None else 'Unavailable'}{time_text}"
        )
    a, b, c = st.tabs(["Analyst verdict", "Feature attribution", "Retrieved evidence"])
    with a:
        st.markdown("**Explanation**")
        st.text(record["explanation"])
        st.markdown("**Recommended defensive action**")
        st.text(record["recommended_action"])
        technique = record["attack_technique"]
        if technique and record["tier_reached"] == 2:
            name = (out.get("attack_technique") or {}).get("name", "")
            st.link_button(
                f"MITRE ATT&CK · {technique} {name}",
                f"https://attack.mitre.org/techniques/{technique.replace('.', '/')}/",
            )
        elif technique:
            st.caption(
                f"Static candidate {technique}. Candidate mapping awaits human review."
            )
        else:
            st.caption("Validated ATT&CK technique unavailable.")
        if detail.get("fallback_used") or out.get("fallback_used"):
            st.warning(
                "Validation ended in a human-review fallback. The Tier-1 prediction remains available above."
            )
    with b:
        shap = detail.get("shap_features") or []
        if shap:
            chart = (
                alt.Chart(pd.DataFrame(shap))
                .mark_bar()
                .encode(
                    x=alt.X("shap_value:Q", title="Signed SHAP contribution"),
                    y=alt.Y("feature:N", sort=None, title=None),
                    color=alt.condition(
                        "datum.shap_value >= 0",
                        alt.value(COLORS[0]),
                        alt.value(COLORS[3]),
                    ),
                    tooltip=[
                        alt.Tooltip("feature:N"),
                        alt.Tooltip("shap_value:Q", format=".4f"),
                    ],
                )
            )
            st.altair_chart(
                chart.properties(height=max(140, 28 * len(shap))),
                use_container_width=True,
            )
            st.caption(
                "Attributions explain the selected Tier-1 class on the model scale."
            )
        else:
            st.info(
                "Feature attribution is available for escalated flows with saved SHAP evidence."
            )
    with c:
        if detail.get("retrieval_query"):
            st.text(detail["retrieval_query"])
        passages = detail.get("passages") or []
        if passages:
            for passage in passages:
                identifier = (
                    passage.get("technique_id")
                    or passage.get("cve_id")
                    or passage.get("document_id")
                    or "Reference"
                )
                with st.expander(identifier):
                    st.text(passage.get("text", ""))
                    url = passage.get("source_url", "")
                    if url.startswith(
                        ("https://attack.mitre.org/", "https://nvd.nist.gov/")
                    ):
                        st.link_button("Open reference", url)
        elif record["evidence_used"]:
            st.write(record["evidence_used"])
            st.caption("The saved record contains evidence identifiers.")
        else:
            st.info("Retrieved passages are unavailable for this flow.")


def _recorded(reports: Path) -> None:
    private = reports / "private_runs"
    samples = reports / "tier2_samples"
    runs = {
        "200-flow real-model pilot": (
            private / "real200.jsonl",
            samples / "real200",
            reports / "run_stats_real200.json",
        ),
        "Compact-prompt validation trial": (
            private / "prompt_comparison/val_compact.jsonl",
            private / "prompt_comparison/val_compact_samples",
            private / "prompt_comparison/val_compact_stats.json",
        ),
        "47-flow unseen-class holdout": (
            private / "zeroday.jsonl",
            samples / "zeroday",
            reports / "run_stats_zeroday.json",
        ),
        "Frozen test sample": (
            (
                private / "test_sample_review_resume.jsonl"
                if (private / "test_sample_review_resume.jsonl").is_file()
                else private / "test_sample_review.jsonl"
            ),
            samples / "test_sample",
            reports / "run_stats.json",
        ),
    }
    opts = [
        label
        for label, value in runs.items()
        if value[0].is_file() and value[0].stat().st_size > 0
    ]
    if not opts:
        st.info(
            "The aggregate reports are available under Overview and Benchmark. Per-flow replay requires the original local JSONL files."
        )
        return
    label = st.selectbox("Saved evaluation", opts)
    path, sample_dir, stats_path = runs[label]
    try:
        records, details = read_recording(path, sample_dir)
    except (OSError, ValueError) as error:
        st.warning(f"Unable to open the recording. {error}")
        return
    stats = read_report(stats_path)
    if label == "Compact-prompt validation trial":
        st.caption(
            "Non-test results. A local replay may serve previously generated responses from cache."
        )
    if stats.get("total_flows") != len(records):
        stats = {}
        st.caption("In-progress recording. Only completed records are displayed.")
    _review(records, details, stats, RECORDED)


def _live(cfg: Config) -> None:
    st.caption(
        "Uploads are scored locally. The built-in validation sample illustrates the pipeline."
    )
    profile = st.radio("Gate profile", ["p05", "p10", "p15"], index=1, horizontal=True)
    source = st.radio(
        "Flow source", ["Validation sample", "Upload CSV"], horizontal=True
    )
    policy = st.selectbox(
        "Tier-2 decision policy", ["Explanation first", "Allow Tier-2 override"]
    )
    prompt_style = st.selectbox(
        "Tier-2 prompt", ["Compact schema-guided prompt", "Original JSON prompt"]
    )
    processed = source == "Validation sample"
    route_pair = processed and st.checkbox(
        "Show one direct and one escalated flow",
        help="Select validation examples by gate decision and predicted class. This is a walkthrough.",
    )
    cap = int(
        st.number_input(
            "Rows to score",
            min_value=1,
            max_value=cfg.eval.sample_cap,
            value=min(12, cfg.eval.sample_cap),
            disabled=route_pair,
        )
    )
    frame = None
    if processed:
        sample = PROJECT_ROOT / cfg.paths.processed / f"{cfg.data.dataset}_val.parquet"
        if sample.exists():
            st.caption(f"Seeded validation sample · up to {cap:,} rows.")
        else:
            st.warning(
                "Processed validation data are unavailable. Upload a feature CSV or use recorded evaluation."
            )
    else:
        upload = st.file_uploader("Flow CSV", type=["csv"])
        if upload is not None:
            try:
                frame, clipped = read_upload(upload, cap, cfg.data.dataset)
                if clipped:
                    st.info(f"This run will score the first {cap:,} rows.")
                with st.expander("Input preview"):
                    st.dataframe(
                        frame.head(5), hide_index=True, use_container_width=True
                    )
            except (UnicodeError, ValueError, csv.Error) as error:
                st.error(f"Invalid CSV. {error}")
    ready = sample.exists() if processed else frame is not None
    if st.button("Analyze flows", type="primary", disabled=not ready):
        st.session_state.pop("live-result", None)
        try:
            from src.pipeline.cascade import load_cascade_from_artifacts

            with st.spinner(
                "Loading the fitted classifier and retrieval index…"
            ), tempfile.TemporaryDirectory(prefix="cascade-ui-") as temp:
                directory = Path(temp)
                config = cfg.model_copy(deep=True)
                config.llm.cache_path = directory / "cache.json"
                config.llm.prompt_version = (
                    "prompt_v2" if prompt_style.startswith("Compact") else "prompt_v1"
                )
                config.pipeline.tier2_policy = (
                    "explanation_first" if policy == "Explanation first" else "override"
                )
                pipeline = load_cascade_from_artifacts(
                    cfg.data.dataset,
                    profile,
                    config=config,
                    tier2_concurrency=1,
                )
                pipeline.run_stats_path = directory / "stats.json"
                pipeline.processed_input = processed
                pipeline.capture_routing_details = True
                if processed:
                    frame = pd.read_parquet(
                        sample, columns=["flow_id", *pipeline.model.feature_columns]
                    )
                    if route_pair:
                        from src.gate.gate import (
                            escalate_mask,
                            flow_tie_scores,
                            uncertainty_scores,
                        )

                        candidates = frame.sample(
                            n=min(1024, len(frame)), random_state=cfg.seed
                        )
                        probabilities = pipeline.calibrator.calibrate(
                            pipeline.model.predict_proba(
                                candidates[pipeline.model.feature_columns]
                            )
                        )
                        scores = uncertainty_scores(
                            probabilities, cfg.gate.entropy_base
                        )
                        gate = pipeline.gate_thresholds
                        routed = escalate_mask(
                            scores["max_probability"],
                            scores["entropy"],
                            gate["max_prob_threshold"],
                            gate["entropy_threshold"],
                            flow_tie_scores(candidates["flow_id"], cfg.seed),
                            gate.get("tie_cutoff", -1),
                        )
                        if not routed.any() or routed.all():
                            raise ValueError(
                                "The sampled pool does not contain both gate decisions. Choose a standard sample."
                            )
                        labels = [
                            pipeline.model.labels[i]
                            for i in probabilities.argmax(axis=1)
                        ]
                        normal = (
                            pd.Series(labels, index=candidates.index)
                            .eq("Normal")
                            .to_numpy()
                        )
                        direct = (
                            (~routed & normal) if (~routed & normal).any() else ~routed
                        )
                        escalated = (
                            (routed & ~normal) if (routed & ~normal).any() else routed
                        )
                        frame = pd.concat(
                            [
                                candidates.loc[direct].head(1),
                                candidates.loc[escalated].head(1),
                            ]
                        )
                    else:
                        frame = frame.sample(
                            n=min(cap, len(frame)), random_state=cfg.seed
                        )
                st.info(
                    "The gate can call the configured local model. Escalated flows may take longer."
                )
                bar = st.progress(0)
                records = []
                for record in pipeline.run_stream(
                    frame.to_dict("records"), batch_size=min(4, len(frame))
                ):
                    records.append(record.model_dump(mode="json"))
                    bar.progress(len(records) / len(frame))
                st.session_state["live-result"] = (
                    records,
                    pipeline.flow_details,
                    read_report(pipeline.run_stats_path),
                    profile,
                    f"{source} | {policy} | {prompt_style}",
                )
        except (
            FileNotFoundError,
            ImportError,
            ValueError,
            RuntimeError,
            OSError,
        ) as error:
            st.error(f"Inference stopped. {error}")
    if "live-result" in st.session_state:
        records, details, stats, run_profile, run_source = st.session_state[
            "live-result"
        ]
        st.caption(f"Last live run · {run_source} · {run_profile}")
        _review(records, details, stats, LIVE)


def _health(cfg: Config, reports: Path) -> None:
    st.title("System status")
    st.caption(f"Configured dataset {cfg.data.dataset} · {cfg.llm.model}")
    _architecture()
    benchmark = read_report(reports / "tier1_benchmark.json")
    fit = selected_run(benchmark, read_report(reports / "tier1_class_results.json"))
    model_path = (
        PROJECT_ROOT / fit["model_path"].replace("\\", "/")
        if fit.get("model_path")
        else None
    )
    items = {
        "Benchmark report": bool(benchmark),
        "Fitted Tier-1 classifier": bool(model_path and model_path.is_file()),
        "Flow preprocessor": (
            PROJECT_ROOT / cfg.paths.models / f"{cfg.data.dataset}_preprocessor.joblib"
        ).is_file(),
        "FAISS index": (PROJECT_ROOT / cfg.rag.index_path).is_file(),
        "Retrieval passages": (PROJECT_ROOT / cfg.rag.passages_path).is_file(),
        "Processed validation sample": (
            PROJECT_ROOT / cfg.paths.processed / f"{cfg.data.dataset}_val.parquet"
        ).is_file(),
        "Calibrator": bool(
            model_path
            and model_path.with_name(f"{model_path.stem}_calibrator.joblib").is_file()
        ),
    }
    try:
        reply = requests.get(cfg.llm.base_url.rstrip("/") + "/api/tags", timeout=2)
        reply.raise_for_status()
        items["Ollama server"] = True
        items["Configured Ollama model"] = any(
            m.get("name") == cfg.llm.model for m in reply.json().get("models", [])
        )
    except (requests.RequestException, ValueError):
        items["Ollama server"] = False
        items["Configured Ollama model"] = False
    st.dataframe(
        pd.DataFrame(
            [
                {"Component": name, "Status": "Available" if ok else "Unavailable"}
                for name, ok in items.items()
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.caption("Refresh rechecks local files and Ollama.")
    st.button("Refresh status")
    runtime = read_report(reports / "ollama_runtime.json")
    if runtime.get("ollama_version"):
        with st.expander("Recorded evaluation environment"):
            st.json(
                {
                    key: runtime[key]
                    for key in (
                        "ollama_version",
                        "loaded_model",
                        "model_details",
                        "nvidia_devices",
                    )
                }
            )
    if not items["Ollama server"]:
        st.info(
            "Recorded evaluation remains available. Start Ollama locally for real Tier-2 inference."
        )


def main() -> None:
    """Render the SOC dashboard and its live and recorded analysis modes."""
    st.set_page_config(
        page_title="Cascade-XID | Security Operations", page_icon="🛡", layout="wide"
    )
    st.markdown(_CSS, unsafe_allow_html=True)
    cfg = load_config(os.environ.get("CASCADE_XID_CONFIG"))
    reports = PROJECT_ROOT / cfg.paths.reports
    with st.sidebar:
        st.header("Cascade-XID")
        st.caption("Security operations research")
        page = st.radio(
            "Workspace",
            [
                "Overview",
                "Flow analysis",
                "Benchmark",
                "Research evidence",
                "System status",
            ],
        )
        st.divider()
        st.caption("Local research prototype · CICIDS2017")
    if page == "Overview":
        _overview(reports)
    elif page == "Flow analysis":
        st.title("Network flow analysis")
        mode = st.radio("Demonstration mode", [RECORDED, LIVE], horizontal=True)
        if mode == RECORDED:
            st.caption("Replay genuine saved outputs. Ollama is optional in this mode.")
            _recorded(reports)
        else:
            _live(cfg)
    elif page == "Benchmark":
        _benchmark(reports)
    elif page == "Research evidence":
        render_research(reports)
    else:
        _health(cfg, reports)


if __name__ == "__main__":
    main()
