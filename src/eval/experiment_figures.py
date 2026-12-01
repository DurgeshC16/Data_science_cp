"""Render research figures only for completed experiments with measured quantities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import Config, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config


def render(cfg: Config) -> None:
    """Write figures from measured experiment reports to the configured figure directory."""
    root = PROJECT_ROOT / cfg.paths.reports
    figures = PROJECT_ROOT / cfg.paths.figures
    figures.mkdir(parents=True, exist_ok=True)

    def chart(name: str, rates: dict, ylabel: str, upper: float = 1.14) -> None:
        fig, ax = plt.subplots(figsize=(max(6, len(rates) * 0.95), 4))
        x = range(len(rates))
        vals = [r["rate"] for r in rates.values()]
        bars = ax.bar(x, vals, color="#326798", width=0.6)
        if all("ci" in r for r in rates.values()):
            lo = [max(0, r["rate"] - r["ci"][0]) for r in rates.values()]
            hi = [max(0, r["ci"][1] - r["rate"]) for r in rates.values()]
            ax.errorbar(x, vals, yerr=[lo, hi], fmt="none", ecolor="#222", capsize=4)
        ax.set_xticks(list(x), labels=list(rates))
        ax.set_ylim(0, upper)
        ax.set_ylabel(ylabel)
        ax.bar_label(bars, fmt="%.3f", padding=4)
        fig.tight_layout()
        fig.savefig(figures / f"{name}.png", dpi=160)
        plt.close(fig)

    if (root / "e3_error_capture.json").exists():
        r = json.loads((root / "e3_error_capture.json").read_text(encoding="utf8"))
        chart(
            "e3_error_capture",
            {
                label: {"rate": r[key] / r["errors"]}
                for label, key in (
                    ("Calibrated gate", "gate_captured"),
                    ("Random escalation", "random_captured"),
                )
            },
            f'Fraction of {r["errors"]} classifier errors captured',
        )
    routing = root / "e3_gate_ablations.json"
    if routing.exists():
        r = json.loads(routing.read_text(encoding="utf8"))
        rates = {
            key.replace("_", "\n"): value["escalation"]
            for key, value in r["routing_ablations"].items()
        }
        chart("e3_gate_ablation_escalation", rates, "Test escalation rate", upper=0.15)
    if (root / "e5.json").exists():
        r = json.loads((root / "e5.json").read_text(encoding="utf8"))
        if "class_escalation" in r:
            chart(
                "e5_zero_day_escalation",
                {f"{k} (n={v['n']})": v for k, v in r["class_escalation"].items()},
                "Escalation rate on 47 held-out flows",
            )
    if (root / "tier2_reliability.json").exists():
        r = json.loads((root / "tier2_reliability.json").read_text(encoding="utf8"))
        chart(
            "tier2_pilot_reliability",
            {
                "JSON objects\n(per response)": r["returned_json_object"],
                "Retried\n(per flow)": r["retry"],
                "Fell back\n(per flow)": r["fallback"],
            },
            "Observed fraction",
        )
    comparison = root / "prompt_comparison.json"
    if comparison.exists():
        r = json.loads(comparison.read_text(encoding="utf8"))
        rates = {
            f"{split}\n{arm}": values["accepted"]
            for split, row in r["splits"].items()
            for arm, values in row["arms"].items()
        }
        if rates:
            chart(
                "tier2_prompt_acceptance", rates, "Fraction accepted by the validator"
            )
    for name in ("e1", "e3", "e4"):
        path = root / f"{name}.json"
        if path.exists():
            r = json.loads(path.read_text(encoding="utf8"))
            if r.get("status") == "complete":
                rates = {
                    k: v["multiclass_exact_accuracy"]
                    for k, v in r["arms"].items()
                    if k != "always_on_random_subsample"
                }
                chart(f"{name}_exact_accuracy", rates, "Exact multiclass accuracy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    render(load_config(parser.parse_args().config))
