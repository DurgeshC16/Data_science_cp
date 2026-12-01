"""Reconcile the published dashboard panels with their measured JSON sources."""

import json

import pandas as pd
import pyarrow as pa
import pytest
from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT, load_config


def test_published_dashboard_provenance() -> None:
    """Compare displayed metrics, study tables, and chart data with source artifacts."""
    reports = PROJECT_ROOT / load_config().paths.reports

    def read(name: str) -> dict:
        return json.loads((reports / f"{name}.json").read_text(encoding="utf8"))

    def chart_frames() -> list[pd.DataFrame]:
        return [
            pa.ipc.open_stream(pa.py_buffer(data.data.data)).read_all().to_pandas()
            for chart in app.get("arrow_vega_lite_chart")
            for data in chart.proto.datasets
        ]

    def cards() -> dict[str, str]:
        return {m.label: m.value for m in app.metric}

    app = AppTest.from_file(str(PROJECT_ROOT / "app/demo.py"), default_timeout=30).run()
    selection = read("tier1_class_results")
    identity = selection["chosen_default"] | {"seed": selection["served_seed"]}

    def served(report: str) -> dict:
        return next(
            run
            for run in read(report)["runs"]
            if all(run[k] == v for k, v in identity.items())
        )

    benchmark = served("tier1_benchmark")["test"]
    routing = read("e3_error_capture")
    reliability = read("tier2_reliability_full")
    matrix = benchmark["confusion_matrix"]
    predicted = dict(zip(matrix["labels"], map(sum, zip(*matrix["matrix"]))))
    expected = {
        "Test flows": f"{benchmark['n_samples']:,}",
        "Attack-label predictions": f"{sum(predicted.values()) - predicted['Normal']:,}",
        "Tier-1 accuracy": f"{benchmark['accuracy']:.2%}",
        "Tier-1 macro-F1": f"{benchmark['macro_f1']:.2%}",
        "p10 escalation": f"{routing['escalations_per_policy'] / routing['n']:.2%}",
        "Human-review fallbacks": f"{reliability['fallback']['count']:,} / {reliability['fallback']['n']:,}",
    }
    assert cards() == expected
    traffic, capture = chart_frames()
    assert dict(zip(traffic["Class"], traffic["Flows"])) == predicted
    assert capture["Captured"].tolist() == [
        routing["gate_captured"],
        routing["random_captured"],
    ]

    app.sidebar.radio[0].set_value("Research Analytics").run()
    assert not app.exception
    tables = {tuple(table.value.columns): table.value for table in app.dataframe}
    report = read("tier1_benchmark")
    models = {"random_forest": "Random Forest", "xgboost": "XGBoost", "mlp": "MLP"}
    aggregate_columns = {
        "Accuracy": "test.accuracy",
        "Macro precision": "test.macro_precision",
        "Macro recall": "test.macro_recall",
        "Macro-F1": "test.macro_f1",
        "p95 latency (ms)": "latency.p95_ms",
        "Batch flows/s": "batch_throughput.flows_per_sec",
    }
    comparison = next(table for cols, table in tables.items() if "Model" in cols)
    for aggregate in report["aggregates"]:
        if aggregate["task"] == "multiclass":
            row = comparison.set_index("Model").loc[models[aggregate["family"]]]
            for column, key in aggregate_columns.items():
                assert row[column] == pytest.approx(aggregate["mean"][key], abs=5e-6)
            assert row["Macro-F1 SD"] == pytest.approx(
                aggregate["std"]["test.macro_f1"], abs=5e-6
            )
    matrix_selector = next(
        box for box in app.selectbox if "confusion matrix" in box.label
    )
    inspected = next(
        run["test"]
        for run in report["runs"]
        if (run["family"], run["task"], run["seed"])
        == (matrix_selector.value, "multiclass", selection["served_seed"])
    )
    confusion = next(frame for frame in chart_frames() if "True class" in frame)
    actual = confusion.pivot(index="True class", columns="Prediction", values="Count")
    labels = inspected["confusion_matrix"]["labels"]
    assert (
        actual.loc[labels, labels].values.tolist()
        == inspected["confusion_matrix"]["matrix"]
    )
    pd.testing.assert_frame_equal(
        tables["precision", "recall", "f1", "support"],
        pd.DataFrame.from_dict(inspected["per_class"], orient="index").round(4),
    )
    profiles = served("gate_report")["test"]["profiles"]
    gate = next(table for cols, table in tables.items() if "Errors captured" in cols)
    for row in gate.to_dict("records"):
        source = profiles[row["Profile"]]
        assert row["Escalated"] == source["n_escalated"]
        assert row["Escalation rate"] == source["escalation_rate"]
        assert row["Errors captured"] == source["n_errors_captured"]
        assert row["Total errors"] == source["n_tier1_errors"]
    calibration = served("calibration_report")
    raw = calibration["metrics"]["test"]["raw"]
    after = calibration["metrics"]["test"]["calibrated"]
    table = tables["Measure", "Before", "After"]
    assert table["Before"].tolist() == [
        raw[key] for key in ("ece", "brier", "log_loss")
    ]
    assert table["After"].tolist() == [
        after[key] for key in ("ece", "brier", "log_loss")
    ]
    curve = next(frame for frame in chart_frames() if "Variant" in frame)
    for name, values in calibration["reliability_curve_test"].items():
        rows = curve[curve["Variant"].eq(name.title())]
        assert rows["Confidence"].tolist() == values["confidence"]
        assert rows["Accuracy"].tolist() == values["accuracy"]
        assert rows["Flows"].tolist() == values["count"]

    outcomes = next(frame for frame in chart_frames() if "Denominator" in frame)
    for row, key in zip(
        outcomes.to_dict("records"), ("returned_json_object", "retry", "fallback")
    ):
        outcome = reliability[key]
        assert (row["Count"], row["Denominator"], row["Fraction"]) == (
            outcome["count"],
            outcome["n"],
            outcome["rate"],
        )

    prompts = read("prompt_comparison")["splits"]
    trial = next(table for cols, table in tables.items() if "Validated IDs" in cols)
    for row in trial.to_dict("records"):
        split = prompts[row["Split"]]
        arm = split["arms"][row["Variant"]]
        assert row["Routed flows"] == split["n"]
        assert row["Accepted"] == round(arm["accepted"]["rate"] * split["n"])
        assert row["Prompt tokens"] == arm["prompt_tokens"]
        assert row["Output tokens"] == arm["output_tokens"]
        assert row["Validated IDs"] == arm["validated_ids"]
    retrieval = read("retrieval_eval")["held_out"]
    assert any(
        f"Recall@3 {retrieval['recall_at_3']:.1%} across {retrieval['n_queries']} queries"
        in paragraph.value
        for paragraph in app.markdown
    )

    e2 = read("e2")["arms"]
    costs = next(
        table for cols, table in tables.items() if "Tokens per 1,000 flows" in cols
    )
    for row in costs.to_dict("records"):
        arm = e2[row["Profile"]]
        assert row["Escalation"] == arm["escalation"]["rate"]
        assert row["Tokens per 1,000 flows"] == pytest.approx(
            arm["per_1000_original_tokens"]
        )
        assert row["Binary macro-F1"] == pytest.approx(arm["binary"]["macro_f1"])
        assert row["Original call p95 (s)"] == pytest.approx(
            arm["original_call_latency_p95_ms"] / 1000
        )
        assert row["Recorded batch p95 (s)"] == pytest.approx(
            arm["batch_response_latency_ms"]["p95"] / 1000
        )
        assert row["Serial replay p95 estimate (s)"] == pytest.approx(
            arm["uncached_batch_response_replay_ms"]["p95"] / 1000
        )

    e3, e4 = read("e3")["arms"], read("e4")["arms"]
    paired = next(table for cols, table in tables.items() if "Attempts" in cols)
    assert paired["Binary macro-F1"].tolist() == [
        e3[k]["binary"]["macro_f1"] for k in ("full", "random")
    ]
    assert paired["Attempts"].tolist() == [
        e3[k]["original_attempts"] for k in ("full", "random")
    ]
    ablations = next(
        table for cols, table in tables.items() if "Tier-2 variant" in cols
    )
    assert ablations["Binary macro-F1"].tolist() == [
        arm["binary"]["macro_f1"] for arm in e4.values()
    ]
    assert ablations["Fallbacks"].tolist() == [arm["fallbacks"] for arm in e4.values()]
    port = read("port_ablation")
    assert tables["Tier-1 features", "Macro-F1"]["Macro-F1"].tolist() == [
        port[key]["macro_f1"] for key in ("with_port", "without_port")
    ]
    variants = tables[
        "Variant", "Escalation", "Error capture", "Observed Tier-1 errors"
    ]
    for row in variants.to_dict("records"):
        key = row["Variant"].replace(" / ", "_")
        arm = read("e3_gate_ablations")["routing_ablations"][key]
        assert row["Escalation"] == arm["escalation"]["rate"]
        assert row["Error capture"] == arm["error_capture"]["rate"]
        assert row["Observed Tier-1 errors"] == arm["error_capture"]["n"]

    detection = reliability["pilot_detection"]["binary"]
    e5 = read("e5")
    zero_day = e5["among_escalated"]["Needs Human Review"]
    for row in tables["Class", "Flows", "Escalated", "Rate"].to_dict("records"):
        source = e5["class_escalation"][row["Class"]]
        assert (row["Flows"], row["Escalated"], row["Rate"]) == (
            source["n"],
            source["count"],
            source["rate"],
        )
    assert cards() == {
        "Original input tokens": f"{reliability['prompt_tokens']:,}",
        "Original output tokens": f"{reliability['output_tokens']:,}",
        "Backend p95": f"{reliability['latency_ms_p95'] / 1000:.2f} s",
        "Tier-1 binary macro-F1": f"{detection['tier1_macro_f1']:.4f}",
        "Override binary macro-F1": f"{detection['cascade_macro_f1']:.4f}",
        "New binary errors": f"{detection['error_changes']['errors_introduced']:,}",
        "Human-review verdicts": f"{zero_day['count']} of {zero_day['n']} escalations",
    }
