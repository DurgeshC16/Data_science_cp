"""Evaluate frozen routing policies on a shared seeded sample of held-out CICIDS flows."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from src.config import Config, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.eval.port_ablation import paired_f1_interval
from src.gate.gate import (
    fit_thresholds,
    escalate_mask,
    flow_tie_scores,
    uncertainty_scores,
)
from src.pipeline.cascade import load_cascade_from_artifacts, select_gate_thresholds
from src.tier1.calibrate import fit_calibrator
from src.tier1.train import _git_commit, compute_metrics
from src.tier2.validate import _ATTACK_IN_TEXT_RE, _cited_attack_ids


def _sample(config: Config, split: str) -> pd.DataFrame:
    path = (
        PROJECT_ROOT / config.paths.processed / f"{config.data.dataset}_{split}.parquet"
    )
    frame = pd.read_parquet(path)
    if len(frame) > config.eval.sample_cap:
        frame, _ = train_test_split(
            frame,
            train_size=config.eval.sample_cap,
            random_state=config.seed,
            stratify=frame["multiclass_label"],
        )
    return frame.reset_index(drop=True)


def _rate(values: np.ndarray, cfg: Config) -> dict:
    if not len(values):
        return {"n": 0, "rate": "not measured", "ci": "not measured"}
    rng = np.random.default_rng(cfg.seed)
    draws = rng.binomial(
        len(values), values.mean(), cfg.eval.bootstrap_resamples
    ) / len(values)
    tail = (1 - cfg.eval.confidence_level) / 2
    return {
        "n": len(values),
        "rate": float(values.mean()),
        "ci": np.quantile(draws, [tail, 1 - tail]).tolist(),
    }


class _NoShap:
    def explain(self, flow: dict) -> list:
        return []


class _NoRag:
    def retrieve(self, query: str, k: int) -> list:
        return []


def evaluate(experiment: str, cfg: Config) -> None:
    """Run the specified E1–E7 protocol with a fixed config and write aggregate evidence."""
    reports = PROJECT_ROOT / cfg.paths.reports
    if experiment == "e5" and (reports / "run_stats_zeroday.json").exists():
        from src.eval.zeroday import evaluate_saved

        evaluate_saved(cfg)
        return
    private = reports / "private_runs" / experiment
    private.mkdir(parents=True, exist_ok=True)
    result = {
        "experiment": experiment,
        "git_commit": _git_commit(),
        "config": cfg.model_dump(mode="json"),
    }
    path = reports / f"{experiment}.json"

    def persist() -> None:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        temporary.replace(path)

    if experiment == "e6":
        with (reports / "attack_lookup_review.csv").open(encoding="utf8") as f:
            reviewed = {
                row["source_label"]: row
                for row in csv.DictReader(f)
                if row["reviewer_code"].strip()
                and row["decision"].lower() == "approved"
            }
        if not reviewed:
            result.update(status="not measured", reason="No human-approved mappings")
            persist()
            return

    pipeline = load_cascade_from_artifacts(
        cfg.data.dataset, "p10", config=cfg, tier2_concurrency=1
    )
    result["evaluation_concurrency"] = pipeline.tier2_concurrency
    pipeline.processed_input = True
    frozen = private / "frozen_sample.parquet"
    if experiment == "e3" and frozen.exists():
        frame = pd.read_parquet(frozen)
    else:
        frame = _sample(cfg, "zeroday_test" if experiment == "e5" else "test")
    ids = frame["flow_id"].astype(str).to_numpy()
    truth = frame["multiclass_label"].to_numpy()
    labels = pipeline.model.labels
    prob = pipeline.calibrator.calibrate(
        pipeline.model.predict_proba(frame[pipeline.model.feature_columns])
    )
    initial = np.asarray(labels)[prob.argmax(axis=1)]
    u = uncertainty_scores(prob, cfg.gate.entropy_base)
    gate = json.loads((reports / "gate_report.json").read_text(encoding="utf8"))
    (fitted,) = [
        r
        for r in gate["runs"]
        if r["task"] == pipeline.model.task
        and r["family"] == pipeline.model.family
        and r["seed"] == pipeline.model.seed
    ]

    def mask(profile: str) -> np.ndarray:
        t = select_gate_thresholds(fitted, profile)
        return escalate_mask(
            u["max_probability"],
            u["entropy"],
            t["max_prob_threshold"],
            t["entropy_threshold"],
            flow_tie_scores(ids, cfg.seed),
            t["tie_cutoff"],
        )

    selected = mask("p10")
    errors = initial != truth
    rng = np.random.default_rng(cfg.seed)
    arms = {"full": selected}
    if experiment == "e2":
        arms = {profile: mask(profile) for profile in ("p05", "p10", "p15")}
    if experiment == "e3":
        # Freeze each calibration and gate variant on its designated splits.
        # The shared reporting frame is used only to score the frozen policies.
        cfg_gate = cfg.gate
        raw_by_split = {}
        frames = {}
        for split in (cfg_gate.calibrator_fit_split, cfg_gate.threshold_fit_split):
            frames[split] = pd.read_parquet(
                PROJECT_ROOT
                / cfg.paths.processed
                / f"{cfg.data.dataset}_{split}.parquet"
            )
            raw_by_split[split] = pipeline.model.predict_proba(
                frames[split][pipeline.model.feature_columns]
            )
        raw_sample = pipeline.model.predict_proba(frame[pipeline.model.feature_columns])
        ablations = {}
        for method in ("none", "isotonic", "sigmoid"):
            fit_split, val_split = (
                cfg_gate.calibrator_fit_split,
                cfg_gate.threshold_fit_split,
            )
            cal = fit_calibrator(
                raw_by_split[fit_split],
                frames[fit_split]["multiclass_label"],
                labels,
                method,
                cfg.data.dataset,
                pipeline.model.task,
                pipeline.model.family,
                pipeline.model.seed,
                fit_split,
            )
            val_scores = uncertainty_scores(
                cal.calibrate(raw_by_split[val_split]), cfg_gate.entropy_base
            )
            sample_probabilities = cal.calibrate(raw_sample)
            test_scores = uncertainty_scores(
                sample_probabilities, cfg_gate.entropy_base
            )
            for variant in ("either", "confidence", "entropy"):

                def inputs(scores: dict) -> tuple[np.ndarray, np.ndarray]:
                    top, entropy = scores["max_probability"], scores["entropy"]
                    # Using the monotone complement for the other side preserves the single-score policy.
                    if variant == "confidence":
                        return top, -top
                    if variant == "entropy":
                        return -entropy, entropy
                    return top, entropy

                t = fit_thresholds(
                    *inputs(val_scores),
                    cfg_gate.target_escalation_rate_min,
                    cfg_gate.target_escalation_rate_max,
                    cfg_gate.grid_steps,
                    flow_tie_scores(frames[val_split]["flow_id"], cfg.seed),
                )
                routed = escalate_mask(
                    *inputs(test_scores),
                    t["max_prob_threshold"],
                    t["entropy_threshold"],
                    flow_tie_scores(ids, cfg.seed),
                    t["tie_cutoff"],
                )
                wrong = np.asarray(labels)[sample_probabilities.argmax(axis=1)] != truth
                ablations[f"{method}_{variant}"] = {
                    "escalation": _rate(routed, cfg),
                    "error_capture": _rate(routed[wrong], cfg),
                }
        result["routing_ablations"] = ablations
        del frames, raw_by_split
    if experiment == "e3":
        random = np.zeros(len(ids), dtype=bool)
        random[rng.choice(len(ids), int(selected.sum()), replace=False)] = True
        arms["random"] = random
        all_sample = np.zeros(len(ids), dtype=bool)
        all_sample[rng.choice(len(ids), min(200, len(ids)), replace=False)] = True
        arms["always_on_random_subsample"] = all_sample
        result["capture"] = {
            "gate": _rate(selected[errors], cfg),
            "random": _rate(random[errors], cfg),
        }
        if errors.any():
            diff = selected[errors].astype(int) - random[errors].astype(int)
            draws = rng.choice(diff, (cfg.eval.bootstrap_resamples, len(diff))).mean(
                axis=1
            )
            tail = (1 - cfg.eval.confidence_level) / 2
            result["gate_minus_random_capture_ci"] = np.quantile(
                draws, [tail, 1 - tail]
            ).tolist()
        result["cost_protocol"] = (
            "Equal count of escalated flows. Actual attempts, tokens and time are reported per arm."
        )
    if experiment == "e4":
        arms.update(no_shap=selected, no_rag=selected, neither=selected)
    if experiment == "e5":
        result["zero_day_escalation"] = _rate(selected, cfg)
        result["test_reference"] = fitted["test"]["escalation_rate"]
        result["per_unseen_class"] = {
            c: _rate(selected[truth == c], cfg) for c in sorted(set(truth))
        }
    result["n"] = len(frame)
    result["tier1"] = compute_metrics(truth, initial, sorted(set(truth) | set(labels)))
    result["arms"] = {}
    result["status"] = "in progress"
    persist()
    original_shap, original_rag = pipeline.shap_explainer, pipeline.retriever
    all_predictions = {}
    first_call_predictions = {}
    first_call_costs = {}
    for arm, selection in arms.items():
        pipeline.escalation_override = set(ids[selection])
        pipeline.shap_explainer = (
            _NoShap() if arm in {"no_shap", "neither"} else original_shap
        )
        pipeline.retriever = _NoRag() if arm in {"no_rag", "neither"} else original_rag
        pipeline.sample_dir = reports / "tier2_samples" / experiment / arm
        pipeline.run_stats_path = private / f"{arm}_stats.json"
        start = time.perf_counter()
        records = pipeline.run_batch(frame.to_dict("records"))
        elapsed = time.perf_counter() - start
        stats = json.loads(pipeline.run_stats_path.read_text(encoding="utf8"))
        if len(records) != len(frame) or sum(
            r.tier_reached == 2 for r in records
        ) != int(selection.sum()):
            raise ValueError("routing or schema record count mismatch")
        # A generic malicious verdict retains the original family where available.
        # Review is flagged in the binary task and counted as an abstention in multiclass.
        final = np.asarray(
            [
                (
                    "Normal"
                    if r.final_classification == "Likely Benign"
                    else base
                    if r.final_classification == "Likely Malicious" and base != "Normal"
                    else r.final_classification
                )
                for r, base in zip(records, initial)
            ]
        )
        binary_truth = frame["binary_label"].to_numpy()
        binary = np.where(final == "Normal", "Normal", "Attack")
        pred_base = np.where(initial == "Normal", "Normal", "Attack")
        all_predictions[arm] = binary
        evidence = {
            "escalation": _rate(selection, cfg),
            "seconds": elapsed,
            "batch_response_latency_ms": stats.get("batch_response_latency_ms"),
            "multiclass_exact_accuracy": _rate(final == truth, cfg),
            "binary": compute_metrics(binary_truth, binary, ["Normal", "Attack"]),
            "binary_f1_difference_vs_tier1_ci": paired_f1_interval(
                binary_truth, binary, pred_base, ["Normal", "Attack"], cfg
            ),
            "actual_calls": stats["llm_calls"],
            "tokens": stats["tokens"],
            "fallbacks": stats["fallbacks"],
            "cache_hits": stats["cache_hits"],
            "monetary_cost": "not measured",
        }
        evidence["multiclass"] = classification_report(
            truth,
            final,
            labels=sorted(set(labels) | set(truth)),
            output_dict=True,
            zero_division=0,
        )
        evidence["multiclass_f1_difference_vs_tier1_ci"] = paired_f1_interval(
            truth, final, initial, sorted(set(labels) | set(truth)), cfg
        )
        if arm == "always_on_random_subsample":
            evidence["subsample_binary"] = compute_metrics(
                binary_truth[selection], binary[selection], ["Normal", "Attack"]
            )
            evidence["subsample_n"] = int(selection.sum())
        calls = []
        first_answers = []
        for record in records:
            if record.tier_reached != 2:
                continue
            sample_path = pipeline.sample_dir / f"{record.flow_id}.json"
            if not sample_path.is_file():
                raise ValueError("Missing escalated-flow telemetry for " + record.flow_id)
            sample = json.loads(sample_path.read_text(encoding="utf8"))
            calls.append(sample)
            try:
                first_answers.append(json.loads(sample["raw_outputs"][0]))
            except (ValueError, IndexError):
                first_answers.append(None)
        if experiment == "e3" and arm in {"full", "random"}:
            # Counterfactual: stop after exactly one backend attempt per escalation.
            # A rejected first response follows the same human-review fallback policy.
            one_call = pred_base.copy()
            eligible = np.flatnonzero(selection)
            if len(calls) == len(eligible) and all(
                sample["call_metrics"] for sample in calls
            ):
                for j, sample in zip(eligible, calls):
                    accepted_benign = (
                        sample["attempts"] == 1
                        and sample["parsed_output"]["classification"] == "Likely Benign"
                    )
                    one_call[j] = "Normal" if accepted_benign else "Attack"
                first_call_predictions[arm] = one_call
                first_call_costs[arm] = {
                    "metered": all(
                        not s["call_metrics"][0].get("error") for s in calls
                    ),
                    "indices": eligible,
                    "first_binary": one_call,
                    "tokens": np.asarray(
                        [
                            [
                                s["call_metrics"][0][key]
                                for key in ("prompt_tokens", "output_tokens")
                            ]
                            for s in calls
                        ],
                        dtype=int,
                    ),
                }
                evidence["one_attempt_per_escalation"] = {
                    "backend_attempts": len(calls),
                    "binary": compute_metrics(
                        binary_truth, one_call, ["Normal", "Attack"]
                    ),
                    "tokens": {
                        k: sum(sample["call_metrics"][0][k] for sample in calls)
                        for k in ("prompt_tokens", "output_tokens")
                    },
                    "protocol": "Replay of the first measured attempt. Rejections flag the flow for review.",
                }
        if calls:
            # Includes the original measured calls when evaluating a cached counterfactual.
            telemetry = [m for sample in calls for m in sample["call_metrics"]]
            evidence["original_tokens"] = {
                k: sum(m[k] for m in telemetry)
                for k in ("prompt_tokens", "output_tokens")
            }
            evidence["original_attempts"] = len(telemetry)
            evidence["retry_rate"] = _rate(
                np.asarray([s["attempts"] > 1 for s in calls]), cfg
            )
            evidence["first_json_object_rate"] = _rate(
                np.asarray([isinstance(a, dict) for a in first_answers]), cfg
            )
            evidence["fallback_rate"] = _rate(
                np.asarray([s["parsed_output"]["fallback_used"] for s in calls]), cfg
            )
            latencies = [
                m["latency_ms"] for m in telemetry if m["latency_ms"] is not None
            ]
            evidence["original_call_latency_p95_ms"] = (
                float(np.percentile(latencies, 95)) if latencies else "not measured"
            )
            evidence["per_1000_original_tokens"] = (
                1000 * sum(evidence["original_tokens"].values()) / len(frame)
            )
            if arm == "always_on_random_subsample":
                # Resample flows so all retries for a single flow stay together.
                rng_cost = np.random.default_rng(cfg.seed)
                per_flow = np.array([
                    [len(s["call_metrics"]),
                     sum(m["prompt_tokens"] for m in s["call_metrics"]),
                     sum(m["output_tokens"] for m in s["call_metrics"])]
                    for s in calls
                ])
                draws = rng_cost.integers(len(calls), size=(cfg.eval.bootstrap_resamples, len(calls)))
                estimates = per_flow[draws].mean(axis=1) * 1000
                tail = (1 - cfg.eval.confidence_level) / 2
                intervals = np.quantile(estimates, [tail, 1-tail], axis=0)
                evidence["always_on_extrapolation_per_1000_flows"] = {
                    key: {"estimate": float(per_flow[:, j].mean() * 1000), "ci": intervals[:, j].tolist()}
                    for j, key in enumerate(("attempts", "prompt_tokens", "output_tokens"))
                }
                evidence["extrapolation_sample_flows"] = len(calls)
            if experiment == "e4":
                raw_correct = []
                raw_binary = pred_base.copy()
                ungrounded = []
                flags = []
                rows_escalated = [r for r in records if r.tier_reached == 2]
                for record in rows_escalated:
                    d = pipeline.details_for_flow(record.flow_id)
                    cited = _cited_attack_ids(d["passages"])
                    flags.append(
                        record.attack_technique in cited
                        if record.attack_technique
                        else None
                    )
                for record, answer in zip(rows_escalated, first_answers):
                    proposed = (
                        answer.get("attack_technique")
                        if isinstance(answer, dict)
                        else None
                    )
                    if proposed is not None:
                        passages = pipeline.details_for_flow(record.flow_id)["passages"]
                        identifiers = set(_ATTACK_IN_TEXT_RE.findall(json.dumps(proposed)))
                        ungrounded.append(
                            not identifiers or not identifiers.issubset(_cited_attack_ids(passages))
                        )
                evidence["no_validator_ungrounded_among_non_null_first_ids"] = _rate(
                    np.asarray(ungrounded), cfg
                )
                evidence["validated_grounding_among_emitted_ids"] = _rate(
                    np.asarray([f for f in flags if f is not None]), cfg
                )
                for pos, raw in zip(np.flatnonzero(selection), first_answers):
                    # Without the validator, read the first response directly.
                    # Missing/unrecognized verdicts remain flagged for binary triage.
                    verdict = (
                        raw.get("classification") if isinstance(raw, dict) else None
                    )
                    raw_binary[pos] = (
                        "Normal" if verdict == "Likely Benign" else "Attack"
                    )
                    if isinstance(raw, dict):
                        raw_correct.append(
                            raw.get("classification")
                            in (
                                "Likely Benign",
                                "Likely Malicious",
                                "Needs Human Review",
                            )
                        )
                    else:
                        raw_correct.append(False)
                evidence["no_validator_binary"] = compute_metrics(
                    binary_truth, raw_binary, ["Normal", "Attack"]
                )
                evidence["validated_minus_unvalidated_binary_macro_f1_ci"] = (
                    paired_f1_interval(
                        binary_truth, binary, raw_binary, ["Normal", "Attack"], cfg
                    )
                )
                evidence["human_reviewed_attack_accuracy"] = "not measured"
                evidence["no_validator_first_response_has_usable_verdict"] = _rate(
                    np.asarray(raw_correct), cfg
                )
        if experiment == "e5":
            evidence["flagged_among_escalated"] = _rate(
                binary[selection] == "Attack", cfg
            )
        if experiment == "e6":
            match = [
                (
                    r.attack_technique in reviewed[y]["reviewed_ids"].split(";")
                    if reviewed[y]["reviewed_ids"]
                    else r.attack_technique is None
                )
                for r, y in zip(records, truth)
                if r.tier_reached == 2 and y in reviewed
            ]
            evidence["reviewed_agreement"] = _rate(np.asarray(match), cfg)
            evidence["reviewed_agreement_by_class"] = {}
            for label, review in reviewed.items():
                acceptable = set(review["reviewed_ids"].split(";")) - {""}
                verdicts = [
                    r.attack_technique
                    for r, y in zip(records, truth)
                    if r.tier_reached == 2 and y == label
                ]
                matches = [
                    v in acceptable if acceptable else v is None for v in verdicts
                ]
                evidence["reviewed_agreement_by_class"][label] = _rate(
                    np.asarray(matches), cfg
                )
        if experiment == "e7":
            from src.eval.rating_export import export_cases

            exported = export_cases(
                frame,
                records,
                pipeline.flow_details,
                pipeline.model.feature_columns,
                private,
                cfg,
            )
            evidence.update(exported=exported, ratings="not measured")
        result["arms"][arm] = evidence
        persist()
    if experiment == "e2":
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        points = []
        for name, arm in result["arms"].items():
            tokens = arm.get("per_1000_original_tokens", 0)
            quality = arm["binary"]["macro_f1"]
            points.append((tokens, quality, name))
            ax.scatter(tokens, quality)
            ax.annotate(name, (tokens, quality))
        frontier = []
        for tokens, quality, name in sorted(points, key=lambda p: (p[0], -p[1])):
            if not frontier or quality > frontier[-1][1]:
                frontier.append((tokens, quality, name))
        ax.plot(
            [p[0] for p in frontier],
            [p[1] for p in frontier],
            linestyle="--",
            alpha=0.7,
        )
        result["token_pareto_profiles"] = [p[2] for p in frontier]
        persist()
        ax.set_xlabel("Original generation tokens per 1,000 flows")
        ax.set_ylabel("Binary macro-F1")
        fig.tight_layout()
        fig.savefig(PROJECT_ROOT / cfg.paths.figures / "e2_quality_vs_tokens.png")
        plt.close(fig)
    if experiment == "e3":
        if len(first_call_predictions) == 2:
            from src.eval.equal_cost import equal_token_control

            if all(arm["metered"] for arm in first_call_costs.values()):
                result["equal_token_cost_sensitivity"] = equal_token_control(
                    first_call_costs, binary_truth, pred_base, cfg
                )
            else:
                result["equal_token_cost_sensitivity"] = {
                    "status": "not measured",
                    "reason": "missing observed first-call token counts",
                }
            result["equal_attempts_gate_minus_random_binary_macro_f1_ci"] = (
                paired_f1_interval(
                    binary_truth,
                    first_call_predictions["full"],
                    first_call_predictions["random"],
                    ["Normal", "Attack"],
                    cfg,
                )
            )
        result["paired_gate_minus_random_binary_macro_f1_ci"] = paired_f1_interval(
            binary_truth,
            all_predictions["full"],
            all_predictions["random"],
            ["Normal", "Attack"],
            cfg,
        )
        persist()

    result["status"] = "complete"
    persist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=[f"e{i}" for i in range(1, 8)])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    evaluate(args.experiment, load_config(args.config))
