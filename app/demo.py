"""Cascade-XID research and analyst dashboard."""

from __future__ import annotations

import csv
import hashlib
import os
import tempfile
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from app.data import (
    FlowRun,
    curate_recordings,
    export_records,
    read_recording,
    read_report,
    read_upload,
    selected_run,
)
from app.overview import (
    ollama_status,
    percent as _percent,
    render_architecture,
    render_overview,
)
from app.replay import decode_replay, encode_replay
from app.research import render_research
from app.visuals import COLORS, render_chart
from src.config import PROJECT_ROOT, Config, load_config

RECORDED = "Recorded demonstration"
LIVE = "Live inference"
MODELS = {"xgboost": "XGBoost", "random_forest": "Random Forest", "mlp": "MLP"}
PAGES = [
    "Overview",
    "Traffic Analysis",
    "Threat Investigation",
    "Research Analytics",
    "System Architecture",
    "Export",
]
CSS = Path(__file__).with_name("dashboard.css")


def _benchmark(reports: Path) -> None:
    st.subheader("Model benchmark")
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
            render_chart(chart.properties(height=172))
    st.dataframe(frame.round(5), hide_index=True, use_container_width=True)
    st.caption(
        f"Means over {len(benchmark['benchmark_settings']['seeds']) if 'seeds' in benchmark['benchmark_settings'] else len(benchmark['aggregates'][0]['seeds'])} seeds. Model selection used validation macro-F1 and p95 latency."
    )
    options = {
        row["family"]: row
        for row in benchmark["runs"]
        if row["task"] == task
        and row["seed"]
        == summary.get("served_seed", benchmark["aggregates"][0]["seeds"][0])
    }
    if not options:
        st.info("Confusion matrix: not measured.")
        return
    family = st.selectbox(
        "Inspect confusion matrix",
        list(options),
        format_func=lambda key: MODELS.get(key, key),
    )
    run = options[family]
    matrix = run["test"]["confusion_matrix"]
    left, right = st.columns([1.35, 1], gap="medium")
    with left, st.container(border=True):
        st.subheader("Confusion matrix")
        normalized = st.checkbox("Normalize each true class", value=True)
        labels = matrix["labels"]
        rows = [
            {
                "True class": actual,
                "Prediction": prediction,
                "Count": row[j],
                "Row fraction": row[j] / sum(row) if sum(row) else 0,
            }
            for actual, row in zip(labels, matrix["matrix"])
            for j, prediction in enumerate(labels)
        ]
        field = "Row fraction" if normalized else "Count"
        chart = (
            alt.Chart(pd.DataFrame(rows))
            .mark_rect(cornerRadius=5, stroke="#101c2c")
            .encode(
                x=alt.X("Prediction:N", sort=labels, axis=alt.Axis(labelAngle=-38)),
                y=alt.Y("True class:N", sort=labels),
                color=alt.Color(
                    f"{field}:Q",
                    scale=alt.Scale(range=["#142641", "#458bcb", "#65e4cc"]),
                ),
                tooltip=[
                    "True class",
                    "Prediction",
                    alt.Tooltip("Count:Q", format=","),
                    alt.Tooltip("Row fraction:Q", format=".2%"),
                ],
            )
            .properties(height=265)
        )
        render_chart(chart)
        st.caption(
            f"{MODELS.get(family, family)} | Seed {run['seed']} | Rows are true classes"
        )
    with right, st.container(border=True):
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


def _go(page: str) -> None:
    st.session_state["workspace"] = page


def _remember(widget: str, state: str) -> None:
    st.session_state[state] = st.session_state[widget]


def _open_case(flow_id: str) -> None:
    st.session_state["current_flow"] = flow_id
    _go("Threat Investigation")


def _filter(run: FlowRun, key: str) -> list[dict]:
    routes = st.radio(
        "Route",
        ["All flows", "Direct / Tier 1", "Escalated / Tier 2"],
        horizontal=True,
        key=f"{key}-route",
    )
    tiers = {"Direct / Tier 1": 1, "Escalated / Tier 2": 2}
    records = [
        r
        for r in run.records
        if routes == "All flows" or r["tier_reached"] == tiers[routes]
    ]
    labels = sorted({r["final_classification"] for r in records})
    decisions = st.multiselect(
        "Decisions", labels, key=f"{key}-decisions", placeholder="All decisions"
    )
    return [
        r for r in records if not decisions or r["final_classification"] in decisions
    ]


def _traffic_result(run: FlowRun) -> None:
    st.session_state["active-run"] = run
    st.subheader("Flow queue")
    st.caption(run.label)
    tiles = st.columns(4)
    routes = sum(r["tier_reached"] == 2 for r in run.records)
    reviews = sum(
        _requires_review(r, run.details.get(r["flow_id"], {})) for r in run.records
    )
    tiles[0].metric("Scored flows", f"{len(run.records):,}")
    tiles[1].metric("Escalations", f"{routes:,}")
    tiles[2].metric("Human review", f"{reviews:,}")
    tiles[3].metric(
        "Backend attempts",
        f"{run.stats['llm_calls']:,}" if "llm_calls" in run.stats else "Not measured",
    )
    if run.cases:
        st.info(
            "This case selection is illustrative. Use a full recorded run for evaluation rates."
        )
    visible = _filter(run, "traffic")
    if not visible:
        st.info("No flows match the current filters.")
        return
    rows = []
    for r in visible:
        key = r["flow_id"]
        detail = run.details.get(key, {})
        item = {
            "Flow": key,
            "Decision": r["final_classification"],
            "Confidence": r["confidence"],
            "Entropy": detail.get("entropy"),
            "Route": "Escalated" if r["tier_reached"] == 2 else "Direct",
            "Review required": _requires_review(r, detail),
        }
        if run.cases:
            item = {"Case": run.cases[key][0], **item}
        rows.append(item)
    signature = hashlib.sha256(
        repr([row["Flow"] for row in rows]).encode()
    ).hexdigest()[:12]
    table = st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"traffic-table-{signature}",
        column_config={
            "Confidence": st.column_config.ProgressColumn(
                "Tier-1 confidence", min_value=0, max_value=1, format="%.5f"
            ),
            "Entropy": st.column_config.NumberColumn(
                "Entropy",
                format="%.6f",
                help="Blank when the recording did not retain entropy.",
            ),
        },
    )
    selected = table.selection.rows
    index = selected[0] if selected else 0
    case = visible[index]["flow_id"]
    a, b = st.columns([2, 1])
    with a:
        picker = st.selectbox(
            "Flow to investigate",
            [row["flow_id"] for row in visible],
            index=index,
            format_func=lambda key: run.cases.get(key, (key, ""))[0],
        )
        st.button(
            "Investigate selected flow",
            type="primary",
            on_click=_open_case,
            args=(picker or case,),
        )
    with b:
        st.button("Export this run", on_click=_go, args=("Export",))


def _investigate(run: FlowRun) -> None:
    keys = [r["flow_id"] for r in run.records]
    focus = st.session_state.get("current_flow")
    selected = st.selectbox(
        "Select a case",
        keys,
        index=keys.index(focus) if focus in keys else 0,
        format_func=lambda key: run.cases.get(key, (key, ""))[0],
    )
    record = next(r for r in run.records if r["flow_id"] == selected)
    detail = run.details.get(selected, {})
    out = detail.get("tier2_output") or {}
    if selected in run.cases:
        name, provenance = run.cases[selected]
        st.caption(f"{name} | {provenance}")
    else:
        st.caption(run.label)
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
        f"{detail['entropy']:.6f}" if "entropy" in detail else "Not measured",
    )
    st.caption(
        f"Tier-1 prediction: {detail.get('tier1_verdict') or (record['final_classification'] if record['tier_reached'] == 1 else 'Unavailable')} · Gate: {'Escalated' if record['tier_reached'] == 2 else 'Accepted'} · {state}"
    )
    gate = run.stats.get("gate_thresholds") or {}
    floor, ceiling = gate.get("max_prob_threshold"), gate.get("entropy_threshold")
    if isinstance(floor, (int, float)) and isinstance(ceiling, (int, float)):
        reasons = []
        entropy = detail.get("entropy")
        if record["confidence"] < floor:
            reasons.append("confidence below threshold")
        if isinstance(entropy, (int, float)) and entropy > ceiling:
            reasons.append("entropy above threshold")
        limits = f"Gate thresholds | Minimum confidence {_percent(floor, 5)} | Entropy ceiling {ceiling:.6g}"
        st.caption(limits + (" | " + ", ".join(reasons) if reasons else ""))
    if record["tier_reached"] == 2:
        attempts = detail.get("attempts")
        elapsed = detail.get("elapsed_ms")
        time_text = f" | {elapsed / 1000:.2f} s" if elapsed is not None else ""
        verdict = out.get("classification") or (
            "Needs Human Review" if _requires_review(record, detail) else "Not measured"
        )
        st.caption(
            f"Tier-2 verdict: {verdict} · Attempts: {attempts if attempts is not None else 'Unavailable'}{time_text}"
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
            render_chart(chart.properties(height=max(140, 28 * len(shap))))
            st.caption(
                "Attributions explain the selected Tier-1 class on the model scale."
            )
        else:
            st.info("SHAP attribution is not measured for this saved flow.")
    with c:
        if detail.get("retrieval_query"):
            st.text(detail["retrieval_query"])
        passages = detail.get("passages") or []
        if passages:
            for passage in passages:
                metadata = passage.get("metadata") or {}
                identifier = (
                    passage.get("technique_id")
                    or passage.get("cve_id")
                    or passage.get("document_id")
                    or metadata.get("document_id")
                    or "Reference"
                )
                title = metadata.get("name")
                with st.expander(f"{identifier} | {title}" if title else identifier):
                    st.text(passage.get("text", ""))
                    score = passage.get("score")
                    if isinstance(score, (int, float)):
                        st.caption(f"Retrieval score {score:.4f}")
                    url = passage.get("source_url") or ""
                    if url.startswith(
                        ("https://attack.mitre.org/", "https://nvd.nist.gov/")
                    ):
                        st.link_button("Open reference", url)
        elif record["evidence_used"]:
            st.write(record["evidence_used"])
            st.caption("The saved record contains evidence identifiers.")
        else:
            st.info("Retrieved passages were not recorded for this flow.")


def _recording_files(reports: Path) -> dict[str, tuple[Path, Path, Path]]:
    private = reports / "private_runs"
    samples = reports / "tier2_samples"
    candidates = {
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
    return {
        name: paths
        for name, paths in candidates.items()
        if paths[0].is_file() and paths[0].stat().st_size
    }


@st.cache_data(show_spinner=False)
def _load_recording(
    label: str, path: Path, sample_dir: Path, stats_path: Path, updated: int
) -> FlowRun:
    records, details = read_recording(path, sample_dir)
    stats = read_report(stats_path)
    if stats.get("total_flows") != len(records):
        stats = {}
    return FlowRun(label, records, details, stats, {})


def _saved_run(label: str, paths: tuple[Path, Path, Path]) -> FlowRun:
    return _load_recording(label, *paths, paths[0].stat().st_mtime_ns)


def _curated(reports: Path) -> FlowRun:
    files = _recording_files(reports)
    empty = FlowRun("No recording", [], {}, {}, {})
    chosen = files.get("Frozen test sample") or files.get("200-flow real-model pilot")
    source = (
        _saved_run(
            "Frozen test sample"
            if "Frozen test sample" in files
            else "200-flow real-model pilot",
            chosen,
        )
        if chosen
        else empty
    )
    label = "Compact-prompt validation trial"
    accepted = _saved_run(label, files[label]) if label in files else empty
    return curate_recordings(source, accepted)


def _recorded(reports: Path) -> None:
    files = _recording_files(reports)
    if not files:
        st.info(
            "The aggregate reports remain available. Per-flow replay requires a genuine local recording."
        )
    sources = (["Curated walkthrough"] if files else []) + [
        *files,
        "Import saved JSON or JSONL",
    ]
    last = st.session_state.get("recording-choice")
    label = st.selectbox(
        "Saved evaluation",
        sources,
        index=sources.index(last) if last in sources else 0,
        key="recording-widget",
        on_change=_remember,
        args=("recording-widget", "recording-choice"),
    )
    try:
        if label == "Curated walkthrough":
            run = _curated(reports)
        elif label == "Import saved JSON or JSONL":
            upload = st.file_uploader("Saved analyst records", type=["json", "jsonl"])
            if upload is None:
                return
            run = decode_replay(upload.getvalue().decode("utf-8-sig"))
        else:
            run = _saved_run(label, files[label])
            if not run.stats:
                st.caption("Complete run counters are unavailable for this recording.")
    except (OSError, ValueError) as error:
        st.warning(f"Unable to open the recording. {error}")
        return
    if run.records:
        _traffic_result(run)
    else:
        st.info(
            "The saved files did not contain matching walkthrough cases. Select a full recording."
        )


def _active_run(reports: Path) -> FlowRun | None:
    active = st.session_state.get("active-run")
    if active:
        return active
    try:
        run = _curated(reports)
        return run if run.records else None
    except (OSError, ValueError):
        return None


def _exports(run: FlowRun) -> None:
    st.caption(run.label)
    visible = _filter(run, "export")
    if not visible:
        st.info("No visible records to export.")
        return
    st.metric("Records in export", f"{len(visible):,}")
    json_data, csv_data = export_records(visible)
    signature = hashlib.sha256(json_data.encode("utf8")).hexdigest()[:16]
    a, b, c = st.columns(3)
    a.download_button(
        "Download JSON report",
        json_data,
        "cascade_results.json",
        "application/json",
        key=f"json-{signature}",
        use_container_width=True,
    )
    b.download_button(
        "Download CSV report",
        csv_data,
        "cascade_results.csv",
        "text/csv",
        key=f"csv-{signature}",
        use_container_width=True,
    )
    try:
        bundle = encode_replay(run, visible)
        bundle_key = hashlib.sha256(bundle.encode("utf8")).hexdigest()[:16]
        c.download_button(
            "Download replay package",
            bundle,
            "cascade_replay.json",
            "application/json",
            key=f"replay-{bundle_key}",
            use_container_width=True,
        )
    except ValueError:
        st.info(
            "This run has evidence the replay package cannot serialize. CSV and JSON reports are available."
        )
    keys = ["flow_id", "final_classification", "confidence", "tier_reached"]
    st.dataframe(pd.DataFrame(visible)[keys], hide_index=True, use_container_width=True)
    st.caption(
        "CSV and JSON contain the validated analyst records. The replay package also includes saved case context, SHAP and retrieved passages when available."
    )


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
                        probabilities = pipeline.model.predict_proba(
                            candidates[pipeline.model.feature_columns]
                        )
                        if pipeline.calibrator is not None:
                            probabilities = pipeline.calibrator.calibrate(probabilities)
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
        except MemoryError:
            st.error(
                "Live inference ran out of available memory. Recorded demonstration remains available."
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
        _traffic_result(
            FlowRun(
                f"Live inference | {run_source} | {run_profile}",
                records,
                details,
                stats,
                {},
            )
        )


def _health(cfg: Config, reports: Path) -> None:
    st.subheader("Component status")
    st.caption(f"Configured dataset {cfg.data.dataset} · {cfg.llm.model}")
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
    server, model = ollama_status(cfg.llm.base_url, cfg.llm.model)
    items["Ollama server"] = server
    items["Configured Ollama model"] = model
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
    st.button("Refresh status", on_click=ollama_status.clear)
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
    """Render the Cascade-XID security operations workspace."""
    st.set_page_config(
        page_title="Cascade-XID | Security Operations", page_icon=None, layout="wide"
    )
    st.markdown(
        f"<style>{CSS.read_text(encoding='ascii')}</style>", unsafe_allow_html=True
    )
    cfg = load_config(os.environ.get("CASCADE_XID_CONFIG"))
    reports = PROJECT_ROOT / cfg.paths.reports
    with st.sidebar:
        st.markdown(
            '<div class="soc-brand"><div class="soc-mark">CX</div>'
            "<div><strong>Cascade-XID</strong><span>Security operations</span></div></div>",
            unsafe_allow_html=True,
        )
        st.divider()
        page = st.radio(
            "Workspace", PAGES, key="workspace", label_visibility="collapsed"
        )
        st.divider()
        st.caption(f"{cfg.data.dataset.upper()} | Local research prototype")
    if page == "Overview":
        render_overview(cfg, reports, bool(_recording_files(reports)), _go)
    elif page == "Traffic Analysis":
        st.title("Traffic Analysis")
        mode = st.radio(
            "Demonstration mode",
            [RECORDED, LIVE],
            horizontal=True,
            index=int(st.session_state.get("selected-mode") == LIVE),
            key="mode-widget",
            on_change=_remember,
            args=("mode-widget", "selected-mode"),
        )
        if mode == RECORDED:
            st.caption("Replay genuine saved results. This mode works offline.")
            _recorded(reports)
        else:
            _live(cfg)
    elif page in {"Threat Investigation", "Export"}:
        st.title(page)
        run = _active_run(reports)
        if run:
            if page == "Threat Investigation":
                _investigate(run)
            else:
                _exports(run)
        else:
            st.info("Open or analyze a run before using this workspace.")
            st.button("Open Traffic Analysis", on_click=_go, args=("Traffic Analysis",))
    elif page == "Research Analytics":
        st.title("Research Analytics")
        benchmark, experiments = st.tabs(["Model benchmark", "Experiment results"])
        with benchmark:
            _benchmark(reports)
        with experiments:
            render_research(reports)
    else:
        st.title("System Architecture")
        render_architecture()
        _health(cfg, reports)


if __name__ == "__main__":
    main()
