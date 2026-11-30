"""Exact token-cost sensitivity analysis for two observed first-attempt routing arms."""

from __future__ import annotations
from typing import Any
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from src.config import Config
from src.eval.port_ablation import paired_f1_interval
from src.tier1.train import compute_metrics


def equal_token_control(
    arms: dict[str, dict[str, np.ndarray]],
    truth: np.ndarray,
    before: np.ndarray,
    cfg: Config,
) -> dict[str, Any]:
    """Thin both arms without labels to equal counts, input tokens, and output tokens."""
    gate, random = arms["full"], arms["random"]
    ng, nr = len(gate["indices"]), len(random["indices"])
    if not ng or not nr:
        return {"status": "not measured", "reason": "empty candidate arm"}
    # Optimize the common number retained. The seeded secondary weights can
    # break ties but can never outweigh retaining even one additional flow.
    rng = np.random.default_rng(cfg.seed)
    n = ng + nr
    c = -(np.ones(n) + rng.random(n) / (n + 1))
    costs = np.concatenate([gate["tokens"].T, -random["tokens"].T], axis=1)
    A = np.vstack([np.r_[np.ones(ng), -np.ones(nr)], costs])
    solution = milp(
        c,
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(A, 0, 0),
        options={"time_limit": cfg.eval.cost_matching_timeout_seconds},
    )
    if solution.x is None:
        return {
            "status": "not measured",
            "reason": "solver found no feasible solution before timeout",
        }
    x = np.rint(solution.x).astype(int)
    if x.sum() == 0 or np.any(A @ x != 0):
        return {"status": "not measured", "reason": "no verified nonempty exact match"}
    predictions = {}
    summaries = {}
    for name, arm, keep in (
        ("gate", gate, x[:ng].astype(bool)),
        ("random", random, x[ng:].astype(bool)),
    ):
        chosen = arm["indices"][keep]
        pred = before.copy()
        pred[chosen] = arm["first_binary"][chosen]
        predictions[name] = pred
        costs_used = arm["tokens"][keep].sum(axis=0)
        summaries[name] = {
            "escalations": len(chosen),
            "input_tokens": int(costs_used[0]),
            "output_tokens": int(costs_used[1]),
            "binary": compute_metrics(truth, pred, ["Normal", "Attack"]),
        }
    return {
        "status": "measured",
        "arms": summaries,
        "optimal_count_proven": solution.status == 0,
        "paired_gate_minus_random_macro_f1_ci": paired_f1_interval(
            truth, predictions["gate"], predictions["random"], ["Normal", "Attack"], cfg
        ),
        "interpretation": "Secondary replay. Label-blind thinning equalizes first-attempt count, input tokens, and output tokens. Dropped routes retain Tier 1. Conditioning on observed token lengths changes the candidate mix. GPU time and monetary cost are not assumed equal.",
    }
